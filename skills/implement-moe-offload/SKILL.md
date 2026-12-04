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

## Skill arguments

Raw arguments: `$ARGUMENTS`

| Argument | Meaning | Default |
|---|---|---|
| `<target>` (first positional) | Local path, git URL, or software name to implement offload in | **required**: ask if missing |
| `--interactive` | The agent **cannot run anything on the GH200**. It writes the commands, the user runs them there and pastes back the output | off: the agent runs commands itself |

Parse these first and record them at the top of the plan file. If a flag is unrecognized,
mention it and carry on rather than guessing what it meant.

## What the modified software must accept (the deliverable's interface)

The skill does not take a count file or a budget. Instead, **the modified target software gains
command-line or config options** for them, so its users can choose the placement at launch:

| Option (adapt the spelling to the target's conventions) | Meaning |
|---|---|
| `--moe-offload-counts PATH` | Routing statistics JSON `{layer_id: {expert_id: count}}`. Its presence enables offload. With the option absent, behavior is exactly as before. |
| `--moe-offload-gpu-experts N` / `--moe-offload-gpu-experts-per-layer K` / `--moe-offload-gpu-budget-gib X` | How many experts stay in HBM: a total, a number per layer, or a byte budget (converted using the real per-expert size, which the software knows). |
| `--moe-offload-policy global\|per-layer` | `global` (default): the hottest (layer, expert) pairs across all layers. `per-layer`: the top-k by count in every layer. |
| `--moe-offload-backend auto\|egm\|numa\|uvm` | The memory mechanism (see below). `auto` (default) picks `egm` for each expert tensor whose per-expert slab fits the EGM granularity, and `numa` for the others (see Phase 3, "Backend(s)"). |
| `--moe-offload-numa-rounding gpu-up\|gpu-down` (only if the `numa` backend is built) | How a page that straddles a GPU/CPU expert boundary is assigned when `mbind` ranges must be page-aligned (see Phase 3, "Granularity"). |

Match the target's conventions: argparse flags and engine-args dataclass fields for vLLM and
SGLang, `common/arg.cpp` options for llama.cpp, config fields or env vars for libraries. Plumb
each option through every layer it must cross (CLI → engine config → model/worker → MoE layer),
including worker processes under TP/EP. Propose the exact names in the design (Phase 3).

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
| `egm` | `cuMemAddressReserve` one VA range; `cuMemCreate` per chunk with `CU_MEM_LOCATION_TYPE_DEVICE` or `CU_MEM_LOCATION_TYPE_HOST_NUMA`; then `cuMemMap` + `cuMemSetAccess` | Explicit and pinned; never migrates | Most deterministic, but coarse: chunk sizes and offsets must be multiples of the allocation granularity, which is 2 MiB in practice. Many models' per-expert slabs are not 2 MiB multiples, so the experts cannot be placed one by one without padding or grouping. |
| `numa` | `mmap` one range, then `mbind` sub-ranges to the CPU NUMA node or the GPU's NUMA node (GH200 exposes HBM as a NUMA node in default mode) | Kernel page policy | Pure host-side APIs; the GPU reaches the memory via ATS. Fine-grained: works at the system page size (often 64 KiB on Grace, sometimes 4 KiB), so it is the **fallback for tensors that EGM's 2 MiB granularity cannot place per expert**. `mbind` needs page-aligned ranges, so boundaries between experts must be rounded explicitly. Verify that the driver doesn't migrate pages. |
| `uvm` | `cudaMallocManaged` one range; `cudaMemAdvise(SetPreferredLocation)` per sub-range to the GPU or host NUMA, plus `SetAccessedBy(gpu)` | Advisory | Easiest to write. Must prefetch and verify placement, because migration is possible. |

Read `references/backends.md` before designing. It has the exact API sequences, granularity
rules, pitfalls, and how to wrap the result as a framework tensor (e.g. `torch.from_blob`).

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

Keep the number of round trips small. A typical run needs about four: (1) the environment check,
(2) build plus the helper unit test, (3) the end-to-end correctness check plus placement
verification, and (4) the benchmark. Combine steps when nothing in between needs a decision.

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
GPU, and whether HBM shows up as a NUMA node. These facts decide which backends are possible.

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
   `ggml_backend_alloc`, etc.), and the **loading path** (how checkpoint shards get copied in).
   Offloading must hook *allocation*, not post-load movement. Allocating everything on the GPU
   first defeats the purpose when the model doesn't fit.
4. **Kernel path**: which kernel consumes the weights (Triton fused_moe, CUTLASS grouped GEMM,
   ggml mul_mat_id, a per-expert loop). Confirm that it accepts a plain device pointer plus
   strides and doesn't assume the caching allocator owns the memory.
5. **Things that move or reallocate weights after load**: weight repacking or permutation for
   kernels, quantization post-processing, `.to(device)`, `.contiguous()`, CUDA-graph capture,
   and tensor/expert parallel sharding. Each one can silently copy the placed tensor back to
   HBM. Plan to apply placement *after* the final repack, or make the repack write into the
   placed buffer.
6. **Existing offload features** (CPU offload flags, `--cpu-offload-gb`, `device_map`). Reuse
   their config plumbing where sensible and don't break them.

Record all of this in the plan file with `path:line` references.

### Phase 3 — Design

Decide and write down the following. If the user is reachable, which is always the case in
`--interactive` mode, **show the design and get confirmation before writing code**.

- **CLI/config options**: give the exact names, types, defaults and help text for the options in
  "What the modified software must accept", and say where each one is parsed and how it reaches
  the MoE layers, including worker processes.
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
- **Backend(s)**: prefer `egm` for determinism, but **do not assume EGM supports the model**.
  EGM maps memory in 2 MiB chunks, so it can place experts one by one only when every per-expert
  slab of a tensor is a multiple of the queried granularity. For each expert tensor of the real
  model (`w13`, `w2`, and any companion scales, zero points or biases you place rather than keep
  on the GPU), compute `slab_bytes = prod(shape[1:]) * itemsize` and check
  `slab_bytes % egm_gran == 0`. Quantized or packed formats (MXFP4, GPTQ/AWQ packing, block-FP8
  scales), unusual hidden/intermediate sizes and TP-sharded slabs often fail this check. Then
  decide per tensor:
  1. The slab is a multiple of `egm_gran`: use `egm`.
  2. Otherwise, **consider falling back to `numa`** for that tensor. It places at page
     granularity, so the effective placement stays very close to the requested one. It is viable
     only if Phase 1 showed HBM as a CPU-less NUMA node and ATS (`pageableMemoryAccess=1`,
     `usesHostPageTables=1`), and if placement holds after warm-up (Phase 5, item 3).
  3. If `numa` is not viable, stay on `egm` and either pad the expert stride up to `egm_gran`
     (only if the kernel honors an expert stride, and accept the wasted memory) or place
     **groups** of experts. Grouping changes the effective placement, so log it. `uvm` is the
     last resort.

  Implement this as the `auto` backend value: decide per tensor at load time, from the real
  shapes, and log which backend each tensor got and why. Mixing `egm` and `numa` tensors in one
  model is fine, since each tensor is its own range. Explicit `egm`, `numa` and `uvm` values force
  one backend, and forcing `egm` onto a misaligned tensor must fail loudly or log the
  padding/grouping it applied. Record the per-tensor slab sizes and the decision table in the plan
  file. Phase 1 results may rule some backends out. Prefer one small native helper (a C++/CUDA
  extension or a C file) that returns a tensor or buffer given
  `(shape, dtype, per-expert placement list, backend)`.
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
  if the kernel honors strides) and rounding placement to groups, which changes the effective
  placement. Then log the effective placement rather than the requested one.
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
- **Multi-GPU**: each rank offloads to its own nearest NUMA node. Global expert ids in the count
  file map to local ids under TP/EP.
- **Non-goals for v1**: runtime re-placement, prefetching to HBM, and online profiling.

### Phase 4 — Implement

- Keep the diff small and isolated:
  - one new module for the allocator/placement helper
  - the placement-selection function and count-file loader
  - a thin hook at the allocation point
  - the option plumbing

  With the options absent, default behavior must be byte-for-byte unchanged.
- Free memory correctly when the tensor dies (`cuMemUnmap`/`cuMemRelease`/`cuMemAddressFree`,
  `munmap`, or `cudaFree`), using a custom deleter.
- Log the effective placement once at startup: per layer, the number of experts and GiB on the
  GPU vs. the CPU, and the weighted GPU hit rate, meaning the fraction of counted expert
  accesses served from HBM. This is the main predictor of decode speed. Also log, per tensor, the
  backend that `auto` chose and why (slab size versus EGM granularity). For `numa` tensors, log
  the page size, the rounding rule, how many boundaries were rounded, and the resulting
  GPU-byte deviation from the requested placement.
- For the `numa` backend, implement the page-alignment rule chosen in Phase 3 in one pure
  function: `(run byte ranges, page_size, rounding) -> page-aligned ranges`. Before each `mbind`
  call, assert that `addr % page_size == 0` and `len % page_size == 0`, and that the ranges don't
  overlap and together cover the whole mapping. Never pass unaligned lengths and rely on the
  kernel's implicit round-up.
- Add a **CPU-only unit test** in the target's test framework for the selection function. Use a
  small synthetic count file and compare against `plan_placement.py` run on the same file. If the
  `numa` backend is built, also test the alignment function with slabs that are not
  page multiples, for both rounding rules, with a run shorter than a page, and with a page size
  of 4 KiB and of 64 KiB. These tests run anywhere, including the agent's machine in
  `--interactive` mode, so run them yourself.
- Write the GH200-side scripts for Phase 5 now, even in direct mode, so the verification is
  reproducible: `moe_offload/gh200/{build,unit_test,e2e_check,bench}.sh`. They launch the
  modified software with the new options, e.g. `--moe-offload-counts`.

For end-to-end checks you need a count file for the real model. Ask the user for one. If none is
available yet, generate a synthetic one with the right layer and expert ids, mark it clearly as
synthetic (file name and plan), and use it only for functional testing.

### Phase 5 — Verify [GH200]

Do not report success for anything that was not actually run and observed, by you in direct mode
or by the user's pasted output in `--interactive` mode. Verify in this order:

1. **Build and unit-test** the helper alone. Allocate a mixed tensor from a small fake placement,
   write it from the CPU, read it in a GPU kernel and compare.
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
   `cuMemGetAllocationPropertiesFromHandle` for egm, `move_pages(…, NULL, status)` or
   `/proc/<pid>/numa_maps` for numa, and
   `cudaMemRangeGetAttribute(LastPrefetchLocation/PreferredLocation)` for uvm. Check that
   `nvidia-smi` HBM usage dropped by the expected offloaded GiB. Re-check **after** a warm-up
   run, because migrations only show up after access.
4. **Correctness**: run the same prompts or inputs with offload off and on. The outputs must be
   identical, or within the numerical tolerance of the target's own tests. Also run the target's
   existing MoE tests.
5. **Performance**: measure tokens/s (prefill and decode, at a couple of batch sizes) and peak
   HBM for the baseline (everything on the GPU, if it fits), for offload at two or three
   budgets, and for the target's existing CPU offload if there is one. Put the table in the plan
   file next to each budget's weighted GPU hit rate.

### Phase 6 — Report

Finish with a concise summary to the user covering:

- what changed, by file
- **the new options with an example launch command**
- the verification results with numbers
- what is untested or still pending
- recommended next steps

Keep `MOE_OFFLOAD_PLAN.md` as the detailed record.

## Bundled files

- `references/backends.md`: API sequences for egm/numa/uvm mixed-placement tensors, the
  egm→numa fallback rule, `mbind` page-alignment rounding, framework wrapping and pitfalls. Read
  it before Phase 3.
- `references/frameworks.md`: where MoE weights live in common targets (vLLM, SGLang,
  llama.cpp, HF transformers, Megatron/DeepSpeed). Read it during Phase 2 if the target is one of
  these. Treat it as a starting hint and confirm against the actual code, since these projects
  change quickly.
- `scripts/gh200_env_check.sh`: read-only environment probe for Phase 1.
- `scripts/plan_placement.py`: the reference placement algorithm. It takes counts plus a budget
  and outputs the expected placement. Port or vendor it into the target (Phase 3), and use it as
  the oracle in tests and verification (Phases 4–5). Run with
  `--help` for all options.
