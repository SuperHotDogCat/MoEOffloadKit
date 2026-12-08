---
name: implement-moe-offload
description: End-to-end workflow for implementing Mixture-of-Experts (MoE) expert offloading on NVIDIA GH200 / Grace Hopper (and other NVLink-C2C coherent CPU+GPU systems) inside a given repository or inference/training software. The target (local path, git URL, or a software name such as vllm, sglang, llama.cpp, transformers, Megatron-LM, DeepSpeed) is the argument; add --interactive when the agent cannot reach the GH200 itself (job systems / batch queues), so it hands the user commands to run and waits for pasted results. The modified software gains its own options (e.g. --moe-offload-counts taking routing statistics {layer_id: {expert_id: count}}, a GPU expert budget, a policy and a backend) and decides at load time which experts stay in HBM. Places some experts of each (E, d_hidden, d_intermediate)-style expert weight tensor in GPU HBM and the rest in Grace CPU LPDDR5X via NUMA APIs (mbind / numa_alloc_onnode), CUDA Unified Memory (cudaMallocManaged + cudaMemAdvise), or CUDA Extended GPU Memory (EGM, cuMemCreate with CU_MEM_LOCATION_TYPE_HOST_NUMA). Use this skill whenever the user wants to add, port, prototype, or plan MoE / expert offload, CPU-resident experts, hot/cold expert placement, or HBM+LPDDR expert splitting in any codebase, or mentions GH200, Grace Hopper, GB200, NVLink-C2C, EGM, ATS, or unified memory together with MoE models (Mixtral, DeepSeek, Qwen-MoE, gpt-oss, etc.) — even if they don't say "offload" explicitly.
argument-hint: <target> [--interactive]
---

# Implement MoE Offload on GH200

You are driving a multi-phase engineering task. The goal is to make a target codebase keep a
subset of MoE experts in GPU HBM and serve the rest directly from Grace CPU memory over
NVLink-C2C, without copying them back to the GPU on every forward pass. Which experts stay in HBM
is decided **at load time, before any forward pass**, from routing statistics that the user of
the modified software passes in as an argument.

## Before you start: load the design rules

Before Phase 0, read the `software-design` skill (`../software-design/SKILL.md`)
and the language references the target needs from its `references/` folder: `cpp.md` and
`cuda.md` for native code, `python.md` for Python glue.
Every phase below applies them: the placement helper is a deep module with a
small interface, placement selection is a pure function, resources have one
owner, and the change fits the existing design instead of bolting on a parallel
one. The target repository's own rules (its `CLAUDE.md`, contributing guide,
lint and format config, error and logging conventions) win over both this skill
and `software-design` wherever they are stricter or more specific.

## Skill arguments

Raw arguments: `$ARGUMENTS`

| Argument | Meaning | Default |
|---|---|---|
| `<target>` (first positional) | Local path, git URL, or software name to implement offload in | **required**: ask if missing |
| `--interactive` | The agent **cannot run anything on the GH200**. It writes the commands, the user runs them there and pastes back the output | off: the agent runs commands itself |

Parse these first and record them at the top of the plan file. If a flag is unrecognized,
mention it and carry on rather than guessing what it meant.

## What the modified software must accept (the deliverable's interface)

The skill does not take a count file or a budget. Instead, **the modified target software lets
its users choose the placement at launch**. It needs the inputs below. **Reuse first**: express
each input through an existing option, config field or mechanism when one already means the
same thing (for example, an existing CPU-offload option gaining a count-based mode, or an
existing memory-budget option), and add a new option only for what nothing existing can
express. Every new option is surface that users must learn and maintainers must keep, and a
parallel option family next to an existing offload feature confuses both. Go option by option
(Ground rule 6; e.g. llama.cpp's `--moe-cache-mib` can be the budget, and a backend option is
not added when only `numa` is built). The names below are the fallback spelling:

| Input (fallback option name; adapt to the target's conventions) | Meaning |
|---|---|
| `--moe-offload-counts PATH` | Routing statistics JSON `{layer_id: {expert_id: count}}`. Its presence enables offload. With the option absent, behavior is exactly as before. |
| `--moe-offload-gpu-experts N` / `--moe-offload-gpu-experts-per-layer K` / `--moe-offload-gpu-budget-gib X` | How many experts stay in HBM: a total, a number per layer, or a byte budget (converted using the real per-expert size, which the software knows). |
| `--moe-offload-policy global\|per-layer` | `global` (default): the hottest (layer, expert) pairs across all layers. `per-layer`: the top-k by count in every layer. |
| `--moe-offload-backend auto\|egm\|numa\|uvm` | The memory mechanism (see below). `auto` (default) picks `numa` when the system supports it (driver NUMA mode + ATS), and otherwise `egm` per tensor, padding or grouping slabs that miss its granularity, with `uvm` last (see Phase 3, "Backend(s)"). |
| `--moe-offload-numa-rounding gpu-up\|gpu-down` (only if the `numa` backend is built) | How a page that straddles a GPU/CPU expert boundary is assigned when `mbind` ranges must be page-aligned (see Phase 3, "Granularity"). |

Match the target's conventions: config dataclass fields exposed through
`vllm/engine/arg_utils.py` for vLLM, fields in `python/sglang/srt/arg_groups/fields/` for
SGLang, `common/arg.cpp` options for llama.cpp, config fields or env vars for libraries. Plumb
each option through every layer it must cross (CLI → engine config → model/worker → MoE layer),
including worker processes under TP/EP, reusing the existing plumbing paths rather than adding a
side channel. Propose the exact names, and which inputs reuse existing options, in the design
(Phase 3).

## Why this works on GH200 (the core idea to keep in mind)

On GH200, the GPU can load directly from CPU-attached LPDDR5X over the coherent NVLink-C2C link,
using hardware address translation (ATS). An expert whose weights live in CPU memory can
therefore be consumed *in place* by the existing GPU kernel, with no staging copy. The cost is
bandwidth: C2C is roughly an order of magnitude slower than HBM. That is why the experts that
stay on the GPU should be the ones routed most often, which is what the count file tells us.

The most valuable trick is the **mixed-placement single tensor**. Keep the expert weight tensor
as one contiguous virtual range of shape `(E, ...)`, with the expert dimension leading, but back
each expert slice with either HBM pages or CPU pages according to the placement. The fused MoE
kernel sees a normal contiguous device pointer and needs *no changes*. All three backends below
can produce such a tensor. They differ in how placement is controlled and how reliable it is.

| Backend | Mechanism | Placement control | Notes |
|---|---|---|---|
| `numa` | `mmap` one range, then `mbind` sub-ranges to the CPU NUMA node or the GPU's NUMA node (only in the driver's NUMA mode; CDMM, the default from driver R615 / CUDA 13.4, gives no HBM to the OS, so GPU-side `mbind` is impossible there) | Kernel page policy | Pure host-side APIs; the GPU reaches the memory via ATS at about 360–370 GB/s from Grace. Fine-grained: works at the system page size (often 64 KiB on Grace, sometimes 4 KiB), so it can place almost any model per expert. **This is the preferred backend**: in practice few models' expert slabs fit EGM's 2 MiB granularity, and EGM reads are about 4× slower. `mbind` needs page-aligned ranges, so boundaries between experts must be rounded explicitly. Verify that the driver doesn't migrate pages. Triton kernels need `cudaHostRegister` on the range (it pins nothing on ATS). |
| `egm` | `cuMemAddressReserve` one VA range; `cuMemCreate` per chunk with `CU_MEM_LOCATION_TYPE_DEVICE` or `CU_MEM_LOCATION_TYPE_HOST_NUMA`; then `cuMemMap` + `cuMemSetAccess` | Explicit and pinned; never migrates | Most deterministic, but slow and coarse, so it is the **fallback when `numa` is not viable** (CDMM driver mode, no ATS). GPU reads of `HOST_NUMA` memory measured about 90 GB/s, roughly 4× slower than numa. Chunk sizes and offsets must be multiples of the minimum allocation granularity (query it; 2 MiB in practice). The CUDA guide calls HOST_NUMA allocations on C2C platforms "EGM"; on bare-metal GH200 no special EGM mode or virtualization is needed. Many models' per-expert slabs are not 2 MiB multiples, so the experts cannot be placed one by one without padding or grouping. triton_kernels (MXFP4) gave wrong results on it. |
| `uvm` | `cudaMallocManaged` one range; `cudaMemAdvise(SetPreferredLocation)` per sub-range to the GPU or host NUMA, plus `SetAccessedBy(gpu)` | Advisory | Easiest to write. Must prefetch and verify placement, because migration is possible. |

Read `references/backends.md` before designing. It has the exact API sequences, granularity
rules, `cudaHostRegister`, release ordering, pitfalls, and how
to wrap the result as a framework tensor. For PyTorch, use **DLPack (`torch.from_dlpack` of a
`kDLCUDA` capsule), not `torch::from_blob`**, which rejects pageable memory because it queries
the pointer.

## Ground rules (apply in every phase)

Read `references/ground-rules.md` before Phase 2; it explains each rule and the phases cite it
by number.

1. **Classify the target, then decide from the whole repository** (archetype A/B/C, see
   `references/repo-archetypes.md`); the archetype is a hint, not the decision.
2. **Offload during model load**, at allocation time, and watch the load-time HBM peak.
3. **Quantization methods may reallocate weights** (e.g. vLLM's Humming backend): list them and
   ask the user which to support beyond the required minimum; unsupported ones fail loudly.
   **BF16, FP8 and MXFP4 are always required**: the work is not complete until all three pass
   Phase 5 (see "Required formats" there).
4. **Default settings keep working**: list feature conflicts and ask the user; default-on
   features must not need switching off, and any unavoidable default change is reported.
5. **Make leaks and errors easy to detect**: one owner per allocation, byte counters checked at
   teardown, every call checked with a message naming the call, arguments and error.
6. **Reuse before adding** options, mechanisms and infrastructure.
7. **Support multiple GPUs where feasible**, or fail at startup for unsupported modes.
8. **Measure with real counts and against every existing offload mode.**

## Execution modes: who runs commands on the GH200

Every phase marked **[GH200]** below needs the GH200 machine. That covers anything that touches
the GPU, and usually building CUDA code too, since the agent's machine may be a different
architecture or have no CUDA. Recon, design, code edits, CPU-only unit tests and
`plan_placement.py` run wherever the agent is.

**Default (direct) mode:** run the commands yourself, then read and record the results.

**`--interactive` mode:** you cannot reach the GH200. It may sit behind a job scheduler, or
the agent may be on a laptop. The user is your hands on that machine, so make each round trip
cheap and unambiguous for them:

1. Batch everything a step needs into **one copy-pasteable command block**. Put the commands in a
   script committed in the target repo under `moe_offload/gh200/` (e.g.
   `step1_env_check.sh`) and give the user a one-liner that runs it. A script beats a long
   paste because it is versioned and re-runnable.
2. State any assumptions the user must check: working directory, which branch or commit to pull,
   module loads, the conda env, and the GPU node allocation. If it is a scheduler system, the
   user knows how to get onto a node (`srun`, `qsub -I`, an `sbatch` wrapper, ...). Do not guess
   their site-specific flags. Say "run this on a GH200 node".
3. Make the scripts write their output to a single file, e.g.
   `moe_offload/gh200/results/step1.txt`. Use `set -x`, print versions, and keep going past
   non-fatal failures so that one round trip yields maximum information. Ask the user to paste
   that file, or its tail if it's huge, or to commit and push it.
4. Say exactly what you expect to see and what each likely outcome means for the next step.
   Then **stop and wait** for the user's reply. Never invent or assume the output of a command
   you did not see.
5. When the results arrive, record them in the plan file, including what passed, what failed and
   the numbers, before moving on.

Keep the number of round trips small. A typical run needs at least four: (1) the environment
check plus a mechanism probe, (2) build plus the helper unit test, (3) the end-to-end
correctness check plus placement verification for **every target format at once**, and (4) the
benchmark. Combine steps when nothing in between needs a decision. Expect extra rounds for
anomalies. A complete vLLM run took about ten, most of them spent bisecting page migration with
targeted probes. How to design probes, and when not to trust them, is in
`references/experiments.md`.

## Workflow

Work through the phases in order. Keep a running log in `MOE_OFFLOAD_PLAN.md` at the root of the
target repo (create it in Phase 0) covering arguments, decisions, file paths, commands run and
results. This matters because the task is long, may span sessions and several round trips, and
the user needs to audit what changed.

### Phase 0 — Resolve the target

- A local path is used as is. A git URL is cloned into the current workspace. For a software
  name, find the official repo (see `references/frameworks.md` for known ones) and clone it
  shallowly.
- Record the commit hash. All later file references are relative to it.
- Create a working branch (e.g. `moe-offload-gh200`). Do not commit unless the user asks. In
  `--interactive` mode the user will need the code on the GH200 machine, so ask how they
  sync it there: pushing a branch, a shared filesystem, or rsync.

### Phase 1 — Environment check [GH200]

Run `scripts/gh200_env_check.sh` (bundled with this skill) on the GH200. In `--interactive`
mode, copy it into `moe_offload/gh200/` and hand it over. It reports the GPU model,
driver/CUDA versions, NUMA topology, the GPU's addressing mode (ATS/HMM), the host NUMA id per
GPU, the driver's coherent memory mode (`NUMA` or CDMM), and whether HBM shows up as a NUMA
node. It also reports the `nvidia_uvm` parameters (`uvm_ats_mode`, `uvm_disable_sam_migration`,
access-counter migration), `numa_balancing` and the zones per node. These facts decide which
backends are possible; record the UVM parameters too, since page migration depends on them.
Since driver R615 /
CUDA 13.4 the default is CDMM, where HBM is not a NUMA node (NUMA mode needs
`options nvidia NVreg_CoherentGPUMemoryMode=numa`); do not assume either mode.

Then run a short **mechanism probe** in the same round trip
(`references/experiments.md`, section 1). It allocates a small placed range with the intended
backend and wraps it as the target's tensor type. Then:
- write it from the CPU;
- read it with the target's real kernel family (a Triton kernel if the target uses Triton);
- check every page's node, repeated 10 times;
- measure the read bandwidth per node with a kernel read.

The answers decide the backend and the allocator language before any design work.

### Phase 2 — Recon the target

Goal: find the exact place where expert weights become device memory. Find and write down:

1. **MoE layer class(es)** and the expert weight tensors with their shapes and layout
   (e.g. vLLM `w13_weight: (E, 2*I, H)`, `w2_weight: (E, H, I)`). The layout doesn't have to be
   exactly `(E, d_hidden, d_intermediate)`. What matters is that **E is the leading, slowest
   varying dimension**, so each expert is one contiguous slab. Also list the companion
   per-expert tensors (quantization scales, zero points, biases). They must follow the same
   placement, or be small enough to keep on the GPU.
2. **Layer and expert id conventions.** Find how the target numbers MoE layers (absolute
   transformer block index, or index among MoE layers only, given that some models have dense
   first layers) and experts (global vs. local-to-rank under expert parallelism). Then compare
   decide which convention the new `--moe-offload-counts` file uses. Ask the user how their
   existing count data numbers layers and experts, and match that. A silent off-by-N mapping
   would put the wrong experts on the GPU and only show up as poor performance. Write the
   mapping down explicitly.
3. **Allocation point**: where these tensors are created (`torch.empty(..., device="cuda")`,
   `ggml_backend_alloc_ctx_tensors_from_buft`, etc.), and the **loading path** (how checkpoint shards get copied in).
   Offloading must hook *allocation during model load*, not post-load movement (Ground rule 2).
   Allocating everything on the GPU first defeats the purpose when the model doesn't fit. Also
   note every temporary GPU buffer the load path creates for expert weights, since it adds to
   the load-time peak.
4. **Kernel path**: which kernel consumes the weights (Triton fused_moe, CUTLASS grouped GEMM,
   ggml mul_mat_id, a per-expert loop). Confirm that it accepts a plain device pointer plus
   strides and doesn't assume the caching allocator owns the memory.
5. **Things that move or reallocate weights after load**: weight repacking or permutation for
   kernels, quantization post-processing, `.to(device)`, `.contiguous()`, CUDA-graph capture,
   and tensor/expert parallel sharding. Each one can silently copy the placed tensor back to
   HBM. Plan to apply placement *after* the final repack, or make the repack write into the
   placed buffer.
6. **Quantization methods that allocate their own buffers** (Ground rule 3). For each MoE
   quantization method or kernel backend the target has, record whether it keeps the loaded
   tensor or allocates a new kernel-specific buffer (and where, `path:line`). This list is what
   you ask the user about in Phase 3.
7. **Existing offload features and the archetype** (Ground rule 1). Find CPU offload flags
   (`--cpu-offload-gb`, `-ot`, `--n-cpu-moe`, `device_map`, ...) and pinned/host allocation
   paths, classify the target as archetype A, B or C with `references/repo-archetypes.md`, and
   note what each existing feature could be reused for: its option, config plumbing,
   allocator, loader hook. Don't break them. List **every** existing budget, CPU-offload,
   expert-cache and loading option (and any the user named) with its meaning and default.
8. **Features that interact with memory or placement, and their defaults** (Ground rule 4).
   List features such as automatic memory fitting (llama.cpp `--fit`), KV-cache sizing from
   free memory, CUDA graphs, memory pools or caching allocators, sleep/offload modes, weight
   reloading, prefix caching, and speculative decoding, each with its default (on/off) and how
   it would behave with externally allocated, partly host-resident expert tensors.
9. **Parallelism** (Ground rule 7). Which multi-GPU modes the target supports (TP, EP, PP,
   data parallel), how experts are sharded and renumbered per rank, how ranks map to GPUs, and
   whether ranks are processes or threads. Note the GPU count of the GH200 system from Phase 1.
10. **Error, logging and test conventions** (Ground rules 5 and 6): the target's error-check
    macros (`CUDA_CHECK`, `GGML_ASSERT`, `C10_CUDA_CHECK`, `TORCH_CHECK`, ...), logger, and
    test framework, which the implementation reuses.
11. **Existing routing instrumentation** (e.g. llama.cpp's `LLAMA_MOE_CACHE_TRACE`, router
    logging, EP load statistics): it can produce real count files (Ground rule 8).

Record all of this in the plan file with `path:line` references.

### Phase 3 — Design

Decide and write down the following. If the user is reachable, which is always the case in
`--interactive` mode, **show the design and get confirmation before writing code**. The design
must also carry these **questions for the user**, and the answers go into the plan file:

- which quantization methods that reallocate weights (Phase 2, item 6) to support now **in
  addition to BF16, FP8 and MXFP4**, which are always in scope, and what the others do when
  combined with offload (fail at startup, or warn and disable offload). Also ask which model
  checkpoints to use for the three required formats;
- each feature conflict found (Phase 2, item 8): what breaks, the options for resolving it, and
  your recommendation. Lead with any change to **default** behavior, since that one needs an
  explicit yes.

Then decide:

- **Integration path**: the archetype from Phase 2, item 7, and the concrete path it implies in
  this repository (`references/repo-archetypes.md`). Say where it deviates from the archetype's
  default path and why, based on the rest of the repository.
- **CLI/config options**: for each input in "What the modified software must accept", say
  whether it reuses an existing option or field (and how its meaning extends) or needs a new
  one, and why reuse was not possible. Give the exact names, types, defaults and help text, and
  say where each is parsed and how it reaches the MoE layers, including worker processes. Add
  the reuse table from Ground rule 6 (a row per Phase 2, item 7 option) and the new-option count.
- **Feature compatibility table**: for each feature from Phase 2, item 8: compatible as is,
  adapted (how), or incompatible (what happens and the message the user sees). With only the
  offload options added to an otherwise default launch, the software must start and run;
  default-on features are adapted rather than requiring the user to switch them off, unless the
  conflict is serious, in which case it is reported (Ground rule 4).
- **Placement selection inside the target**: at load time, after the model config is known and
  *before* any expert weight is allocated, the software reads the count file and computes
  `{layer: (gpu_experts, cpu_experts)}` once. The algorithm must match the bundled reference
  `scripts/plan_placement.py`, so read it:
  - `global` sorts all (layer, expert) pairs by count, descending, and takes the top N.
    `per-layer` takes the top K in each layer.
  - Experts missing from the file count as 0.
  - Ties are broken deterministically: higher count, then lower layer id, then lower expert id.
  - A byte budget is converted to N with the real per-expert byte size: all per-expert tensors
    of one expert in one layer, including scales, at their stored dtype.

  For Python targets, vendor a trimmed copy of the selection function. For C++ targets
  (llama.cpp etc.), port it and keep it small. Put it in one place that every rank calls, with
  the same result on every rank.
- **Validation of the count file** (fail loudly at load time): unknown layer ids, expert ids
  `>= E`, negative counts, or a layer-numbering mismatch. The file's ids use the convention
  recorded in Phase 2, item 2. Write that convention into the option's help text. A typo must
  never silently fall back to putting everything on the GPU.
- **Backend(s)**: **prefer `numa`**. It places at page granularity (64 KiB or 4 KiB), so it can
  place almost every model per expert, with the effective placement within a page of the
  requested one, and its Grace-side reads are about 4× faster than egm's. `egm` maps 2 MiB
  chunks and can place experts one by one only when
  every per-expert slab is a multiple of its granularity, which few models satisfy: quantized or
  packed formats (MXFP4, GPTQ/AWQ packing, block-FP8 scales), unusual hidden/intermediate sizes
  and TP-sharded slabs usually fail it. Decide in this order:
  1. **`numa`** for every placed tensor (`w13`, `w2`, and any companion scales, zero points or
     biases you place rather than keep on the GPU), when Phase 1 showed the driver in NUMA mode
     with HBM as a CPU-less NUMA node (not CDMM, where that node has no memory) and ATS
     (`pageableMemoryAccess=1`, `usesHostPageTables=1`), and placement holds after warm-up
     (Phase 5, item 3).
  2. If the driver is in CDMM, `numa` needs NUMA mode (`NVreg_CoherentGPUMemoryMode=numa`, a
     driver reload or reboot, usually an administrator's decision). **Ask the user** whether
     switching is possible before choosing a fallback, and record the answer.
  3. Otherwise, **`egm`** per tensor: compute `slab_bytes = prod(shape[1:]) * itemsize` (after
     sharding and repacking) and use it directly when `slab_bytes % egm_gran == 0`. If not, pad
     the expert stride up to `egm_gran` (only if the kernel honors an expert stride; accept the
     wasted memory) or place **groups** of experts, which changes the effective placement, so
     log it.
  4. `uvm` is the last resort.

  Implement this as the `auto` backend value: decide at load time, from the system and the real
  shapes, and log which backend each tensor got and why. Mixing `numa` and `egm` tensors in one
  model is fine, since each tensor is its own range. Explicit `egm`, `numa` and `uvm` values force
  one backend, and forcing `egm` onto a misaligned tensor must fail loudly or log the
  padding/grouping it applied. Record the per-tensor slab sizes and the decision table in the plan
  file. Phase 1 results may rule some backends out. Prefer one small helper that returns a
  tensor or buffer given `(shape, dtype, per-expert placement list, backend)`.
  - For C/C++ targets, the helper is a native module.
  - For Python targets, ask the user whether a native build is acceptable. A pure-Python `ctypes`
    helper (mmap, madvise, raw `mbind` / `move_pages` syscalls, a DLPack capsule) was verified
    end to end and needs no build. That matters when the target's extensions do not build
    against the installed framework, as in NGC containers.
- **Mapping layout**: the placement is per layer and arbitrary, so the GPU experts in a layer
  generally aren't contiguous. Choose between these two options:
  1. Map each run of same-placement experts separately. No changes to the model, but more
     mappings, and each run must meet the granularity.
  2. Permute experts at load time so that GPU experts form a prefix. This needs only two
     mappings per tensor, but the router's output ids **must** be remapped consistently. That
     touches the routing code and is a correctness risk.

  Default to option 1 unless granularity forces otherwise.
- **Granularity**: compare the per-expert slab size of each tensor with 2 MiB (egm) or the page
  size (numa/uvm). If a slab is not a multiple, choose between padding the expert stride (only
  if the kernel honors strides) and
  rounding placement to groups, which changes the effective placement. Then log the effective
  placement rather than the requested one.
- **`mbind` page alignment (numa backend): decide the rounding direction explicitly.** `mbind`
  returns `EINVAL` unless `addr` is a multiple of the system page size
  (`sysconf(_SC_PAGESIZE)`, not a hard-coded 4 KiB), and the kernel silently rounds `len` *up* to
  a whole page. Passing raw expert byte offsets therefore either fails or quietly assigns the
  straddling page to whichever run's `mbind` happened to cover it, depending on call order. The
  design must choose one rule for every GPU/CPU boundary that is not page-aligned, and record it
  in the plan:
  - `gpu-up` (recommended default): round GPU runs **up**, outward to page boundaries, so the
    straddling page goes to HBM. Every selected hot expert is served entirely from HBM. HBM use
    can exceed the requested budget by at most `(number of GPU/CPU boundaries) × page_size`.
  - `gpu-down`: round GPU runs **down**, inward, so the straddling page goes to the CPU. The HBM
    budget is a hard upper bound, but the first and last bytes of some hot experts are read over
    C2C.

  Choose `gpu-down` when the byte budget is a hard limit, for example when the model barely fits.
  Otherwise choose `gpu-up`. Expose the choice as the `--moe-offload-numa-rounding` option, or
  fix it as a named constant if you don't add the option, but never leave it implicit. A run
  shorter than a page can collapse to zero length after rounding. In that case, skip its `mbind`
  and report that expert's bytes under the neighbouring placement. The exact algorithm is in
  `references/backends.md`, section 3.
- **Multi-GPU** (Ground rule 7): support every parallel mode the target offers where feasible.
  Each rank offloads its own experts to its own GPU's nearest CPU NUMA node (from Phase 1, not
  assumed to be node 0). Global expert ids in the count file map to local ids under TP/EP, and
  a TP-sharded slab's size is the per-rank slice, which changes the granularity check. Say
  whether the budget is per GPU or total, and make every rank compute the same placement from
  the same inputs. List any mode left unsupported, with the startup error it produces.
- **Errors and leak accounting** (Ground rule 5): which error macro is used (the target's own,
  or one new small macro), the message format, which invariants are asserted where, and how
  mapped/released bytes are counted and checked at teardown.
- **Non-goals for v1**: runtime re-placement, prefetching to HBM, and online profiling.

### Phase 4 — Implement

- Keep the diff small and isolated:
  - one new module for the allocator/placement helper
  - the placement-selection function and count-file loader
  - a thin hook at the allocation point
  - the option plumbing

  With the options absent, default behavior must be byte-for-byte unchanged. With only the
  offload options added, every default-on feature behaves as the compatibility table in
  Phase 3 says.
- Reuse what Phase 2 found (Ground rule 6): extend the existing offload or option plumbing,
  allocator hooks, logger, error macros and test framework instead of writing parallel ones.
- Free memory correctly when the tensor dies (`cuMemUnmap`/`cuMemRelease`/`cuMemAddressFree`,
  `munmap`, or `cudaFree`), using a custom deleter or RAII type as the only release path.
  Synchronize the device before unmapping (kernels still queued read the range through ATS, and
  unmapping under them is an illegal memory access). Defer the unmap while a CUDA graph is
  being captured.
- For the `numa` backend with kernels that validate pointers (Triton), `cudaHostRegister` the
  whole mapping after the last `mbind` / re-bind, and unregister before `munmap`
  (`references/backends.md`, section 3).
- If post-load processing can replace or repack placed tensors (Ground rule 3), hook the
  framework's replace path so that a grown result gets a placed copy with the same per-expert
  mask. Re-bind ranges whose slab size changed in place. After processing, fail if any kernel
  weight is no longer in placed memory.
- Make leaks and errors detectable (Ground rule 5): check every system and CUDA call through
  the chosen error macro, with messages naming the call, its arguments and the
  `errno`/CUDA error string; handle the documented error cases from the man pages and API docs
  individually where they need different action (`EINVAL` alignment vs. `ENOMEM` vs. `EPERM`).
  Keep per-backend counters of bytes mapped and released, log them at shutdown, and assert that
  the live count returns to zero when the model is torn down.
- When a feature conflict was accepted in Phase 3, make the software report it at startup
  (name the feature, what changed, and why), and make unsupported combinations (an unsupported
  quantization method, an unsupported parallel mode) fail at startup with a message that says
  what to change.
- Log the effective placement once at startup: per layer, the number of experts and GiB on the
  GPU vs. the CPU, and the weighted GPU hit rate, meaning the fraction of counted expert
  accesses served from HBM. This is the main predictor of decode speed. Also log, per tensor, the
  backend that `auto` chose and why (system mode for `numa`; slab size versus granularity for `egm`). For `numa` tensors, log
  the page size, the rounding rule, how many boundaries were rounded, and the resulting
  GPU-byte deviation from the requested placement.
- For the `numa` backend, implement the page-alignment rule chosen in Phase 3 in one pure
  function: `(run byte ranges, page_size, rounding) -> page-aligned ranges`. Before each `mbind`
  call, assert that `addr % page_size == 0` and `len % page_size == 0`, and that the ranges don't
  overlap and together cover the whole mapping. Never pass unaligned lengths and rely on the
  kernel's implicit round-up. Disable transparent huge pages on the mapping and bind every range
  before any page of it is touched (references/backends.md, section 3, "Transparent huge
  pages"): `mbind` returns success but does not move pages that already exist.
- Build a **page-residency check** into the placement helper: after the weights are loaded,
  query the node or location of every page of every placed range (`move_pages` for numa, the
  allocation properties for egm) and count device-range pages off the GPU node and host-range
  pages off the CPU node. Run it at load time if it is cheap enough for this model size (one
  `move_pages` call per range), otherwise behind an environment variable that the Phase 5
  scripts set. Log the counts with a few sample offsets, and fail or warn loudly when either
  count is non-zero. Expose it as a function that the e2e scripts can also call **after
  serving**. A load-time check cannot see pages that the driver moves on access.
- Add a **CPU-only unit test** in the target's test framework for the selection function. Use a
  small synthetic count file and compare against `plan_placement.py` run on the same file. If the
  `numa` backend is built, also test the alignment function with slabs that are not
  page multiples, for both rounding rules, with a run shorter than a page, and with a page size
  of 4 KiB and of 64 KiB. These tests run anywhere, including the agent's machine in
  `--interactive` mode, so run them yourself.
- Write the GH200-side scripts for Phase 5 now, even in direct mode, so the verification is
  reproducible: `moe_offload/gh200/{build,unit_test,e2e_check,bench}.sh`. They launch the
  modified software with the new options, e.g. `--moe-offload-counts`.

For end-to-end checks you need a count file for the real model. Ask the user for one. If they
have none, collect real counts with the target's instrumentation (Ground rule 8). Only if
neither is possible, generate a synthetic file with the right layer and expert ids, mark it
clearly as synthetic (file name and plan), and use it only for functional testing.

### Phase 5 — Verify [GH200]

Do not report success for anything that was not actually run and observed, by you in direct mode
or by the user's pasted output in `--interactive` mode.

**Required formats: the implementation is complete only after BF16, FP8 and MXFP4 have each
passed items 2–4 end to end** (placement equal to the oracle, every placed page on its node
after serving, output and perplexity equal to offload off). The three formats take different
paths:
- **BF16**: plain expert weights, often re-laid out by the default kernel.
- **FP8** (block or per-tensor): small per-expert scales, and on SM90 often a Triton kernel,
  which validates pointers.
- **MXFP4** (e.g. gpt-oss): packed weights swizzled after load, often owned by a separate kernel
  package (`triton_kernels`).

Each exposed problems the others didn't.
- Run all three in the **first** end-to-end round, so format-specific failures show up early.
- A format that fails for reasons outside the offload (a broken kernel package, a missing
  build) is still **not done**. Fix the environment and rerun (for example, a matching
  `triton_kernels`, `references/frameworks.md`); don't drop the format.
- If a format cannot be run at all (no checkpoint, the target has no kernel for it on this GPU),
  report the work as **incomplete**, say which format and why, and ask the user. Never call it
  finished.
- Other formats (int4 GPTQ/AWQ, NVFP4, ...) are added per the Phase 3 answers.

Verify in this order:

1. **Build and unit-test** the helper alone. Allocate a mixed tensor from a small fake placement,
   write it from the CPU, read it in a GPU kernel and compare.
   - Use the target's real kernel family (Triton if the target uses it), repeat the read at least
     10 times, and check every page's node after each read.
   - Measure bandwidth with a kernel read, not `copy_`. The copy engine reads pageable memory at
     about 380 GB/s from either node.
   - Run an allocate/free loop that ends with queued kernels still using the tensor.

   See `references/experiments.md`.
2. **Placement matches the options.** The startup log of a real launch must equal
   `plan_placement.py` run on the same count file and budget:
   ```bash
   python3 <skill-dir>/scripts/plan_placement.py COUNTS.json --num-experts E \
       [--expert-bytes B] (--gpu-experts N | --gpu-experts-per-layer K | --gpu-budget-gib X) \
       [--policy global|per-layer] -o expected_placement.json
   ```
   Compare per layer, allowing for documented granularity rounding. For `numa` tensors, pass
   `--granularity $(getconf PAGESIZE)` so the alignment warning reflects the page size rather
   than 2 MiB. The only expected differences are the boundary pages that the rounding rule
   moved.
3. **Placement is real.** Query the location of each chunk:
   `cuMemRetainAllocationHandle` + `cuMemGetAllocationPropertiesFromHandle` (then `cuMemRelease`)
   for egm; `move_pages(…, NULL, status)`, `/proc/<pid>/numa_maps` or `numastat -p <pid>` for
   numa; and for uvm `cudaMemRangeGetAttribute` with
   `cudaMemRangeAttributePreferredLocationType/Id` and `...LastPrefetchLocationType/Id` (the
   plain `PreferredLocation`/`LastPrefetchLocation` attributes cannot report a host NUMA node;
   with CUDA 13.4+, `cudaMemGetLocationInfo` reports actual residency). Check that HBM usage
   dropped by the expected offloaded GiB: `nvidia-smi` for egm/uvm, and the HBM NUMA node in
   `numastat` for numa. Re-check **after** the e2e run has served its prompts, not only after a
   short warm-up, because migrations only show up after repeated access.

   Totals are not enough. `numa_maps`, `numastat` and `nvidia-smi` give per-node sums, which can
   hide a misplacement of about 1% (in one run, a single transparent huge page kept 131 MiB of
   device ranges on the host node, and the totals looked plausible). Run the page-residency check
   from Phase 4 over **every placed range**, right after load and again after the warm-up. The
   counts of device-range pages off the GPU node and host-range pages off the CPU node must both
   be zero. Also compare the resident GPU-node bytes with the placement log's effective GPU
   bytes, which must agree to the page. If they don't, find out which pages are wrong (tensor,
   range, offset) before moving on.
4. **Correctness**: run the same prompts or inputs with offload off and on. The outputs must be
   identical, or within the numerical tolerance of the target's own tests. Greedy text alone is
   a weak check, because a short generation can match even when some logits differ. Also compare
   **perplexity** (or the target's evaluation loss or logprobs) on the same text, chunks and
   context size with offload off and on. With identical kernels it should match exactly; record
   both values in the plan. If a kernel may be nondeterministic (vLLM's Humming int4 MoE is),
   run `off` twice first, and judge offload against that spread. Also run the target's
   existing MoE tests.
5. **Load-time peak and defaults.** Record peak HBM *during* model load with offload on, and
   check that it stays below the HBM size for a model that does not fit without offload. Launch
   once with the target's default settings plus only the offload options, and confirm it starts
   and serves without turning anything else off.
6. **No leaks.** Load and tear down the model (or the helper) several times in one process, and
   check that the byte counters return to zero and that HBM use (`nvidia-smi`) and CPU NUMA
   usage (`numastat -p <pid>` or `/proc/<pid>/numa_maps`) do not grow. Run the helper unit
   test under `compute-sanitizer --tool memcheck --leak-check full`; it only tracks CUDA
   driver/runtime allocations, so `mmap`/`mbind` memory (numa backend) is checked through the
   counters and `numastat` / `numa_maps`.
7. **Multi-GPU**, if the target supports it and the GH200 system has more than one GPU: repeat
   items 2–4 with the parallel modes from the design, and check that each rank's memory sits
   on its own GPU's NUMA node.
8. **Performance**: measure tokens/s (prefill and decode, at a couple of batch sizes) and peak
   HBM for the baseline (everything on the GPU, if it fits), for offload at two or three
   budgets, and for **every existing offload mode at the same total HBM**, caches included
   (Ground rule 8). Put the table in the plan file next to each budget's GPU hit rate on the
   held-out counts.

### Phase 6 — Report

Finish with a concise summary to the user covering:

- what changed, by file, the option reuse table and the number of new options
- **the new or extended options with an example launch command**
- **every change to default behavior and every feature that is now incompatible with
  offload**, with the reason, put first if there is any
- which quantization methods and parallel modes are supported, and which fail at startup
- a row for each of **BF16, FP8 and MXFP4**: the model, the kernel used, PASS/FAIL for placement,
  after-serving residency and output equality, and decode speed. If any of the three is missing
  or failing, say first that the work is **incomplete**
- the verification results with numbers
- what is untested or still pending
- recommended next steps

Keep `MOE_OFFLOAD_PLAN.md` as the detailed record.

## Bundled files

- `references/ground-rules.md`: the eight ground rules with their reasoning and specifics.
  Read it before Phase 2.
- `references/repo-archetypes.md`: the three integration archetypes (A: offload exists and
  the GPU computes; B: offload exists and the CPU computes; C: no offload) and the default
  integration path for each. Read it during Phase 2.
- `references/backends.md`: API sequences for egm/numa/uvm mixed-placement tensors, the
  numa-first backend choice with the egm fallback, `mbind` page-alignment rounding, framework wrapping and pitfalls. Read
  it before Phase 3.
- `references/experiments.md`: how to sequence probes, unit tests and e2e runs; when a probe
  can be trusted; how to measure placement, bandwidth, correctness and speed without fooling
  yourself. Read it before writing the first GH200 script.
- `references/frameworks.md`: where MoE weights live in common targets (vLLM, SGLang,
  llama.cpp, HF transformers, Megatron/DeepSpeed). Read it during Phase 2 if the target is one of
  these. Treat it as a starting hint and confirm against the actual code, since these projects
  change quickly.
- `scripts/gh200_env_check.sh`: read-only environment probe for Phase 1.
- `scripts/plan_placement.py`: the reference placement algorithm. It takes counts plus a budget
  and outputs the expected placement. Port or vendor it into the target (Phase 3), and use it as
  the oracle in tests and verification (Phases 4–5). Run with
  `--help` for all options.
