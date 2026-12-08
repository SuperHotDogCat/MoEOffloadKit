# Where MoE expert weights live in common targets

These are starting points for Phase 2 recon, checked against each project's default branch in
December 2026. The projects refactor often, so confirm every path, class name, flag and shape
with `grep` against the checked-out commit before relying on it. Record what you actually find
in `MOE_OFFLOAD_PLAN.md`. The archetype letters refer to `repo-archetypes.md`.

## vLLM — https://github.com/vllm-project/vllm

- **Layer and allocation.** Models call `FusedMoEFactory(...)`
  (`vllm/model_executor/layers/fused_moe/layer.py`), which builds a `MoERunner`
  (`fused_moe/runner/moe_runner.py`). The expert weights are owned by `RoutedExperts`
  (`fused_moe/routed_experts.py`), whose `quant_method.create_weights(layer=self, ...)`
  allocates them. The unquantized method is `UnquantizedFusedMoEMethod`
  (`fused_moe/unquantized_fused_moe_method.py`).
- **Shapes.** `w13_weight` is `(E, 2*I, H)` (gate and up fused; `(E, I, H)` for a non-gated
  activation) and `w2_weight` is `(E, H, I)`, with optional `w13_bias` `(E, 2*I)` and `w2_bias`
  `(E, H)`. E is the leading dimension, which is what the offload needs. Quantized methods add
  per-expert scale tensors such as `w13_weight_scale`.
- **Reallocation after load (Ground rule 3).** `process_weights_after_loading` converts weights
  to the selected kernel's format and installs new tensors via `replace_parameter`. This happens
  **even for unquantized weights** on several backends (AITER shuffle, FlashInfer CuteDSL / TRTLLM
  block layouts, padding on ROCm); only the plain Triton path keeps the loaded tensors
  untouched. Whether the *storage* survives depends on `replace_parameter` (next bullets). The
  kernel backend is chosen by the oracles in `fused_moe/oracle/` and by `--moe-backend`.
- **Humming** (https://github.com/vllm-project/humming): a JIT-compiled CUDA GEMM library for
  quantized dense and MoE GEMMs (package `humming-kernels`). vLLM uses it as an MoE backend
  (`--moe-backend humming`, `fused_moe/experts/fused_humming_moe.py`), a linear backend, and a
  quantization method (`--quantization humming`). On SM90 (GH200) it is ranked ahead of Marlin
  (`quantization/utils/humming/priority.py`), so it is a likely path on this hardware.
  `quantization/utils/humming/moe.py::convert_to_humming_moe_kernel_format` converts, may
  requantize, and pads (N to a multiple of 256, K to 128) `w13`/`w2` and their scales, replacing
  the layer parameters with newly allocated tensors, so the placement is lost unless hooked.
- **Existing offload (archetype A for the UVA backend only).** `--offload-backend auto|uva|prefetch`
  (`vllm/config/offload.py`):
  - `uva`: `--cpu-offload-gb` and `--cpu-offload-params`. The params option selects parameters
    by consecutive full name segments of the **real module path**. For MoE experts that path is
    `model.layers.N.mlp.experts.routed_experts.w2_weight`, so `experts.w2_weight` matches
    nothing; use `routed_experts.w2_weight`. In one run, a whole-tensor baseline with the short
    filter silently offloaded nothing: check the log of every baseline.
    `vllm/model_executor/offloader/uva.py` copies parameters to pinned
    CPU memory and replaces `p.data` with a GPU view of it (`_vllm_is_uva_offloaded = True`), so
    GPU kernels read host memory in place. `make_layers` (`models/utils.py`) calls
    `get_offloader().wrap_modules(...)` per decoder layer.
  - `prefetch`: `--offload-group-size`, `--offload-num-in-group`, `--offload-prefetch-step`,
    `--offload-params`. Asynchronous H2D copies; the GPU does not compute on host memory.
  - Reusable hooks: `model_loader/utils.py::device_loading_context` re-offloads UVA parameters
    that a quant method replaced with a new device tensor (the existing fix for "repack lost the
    placement"), and `fused_moe/fused_moe.py::_weights_host_resident` reads
    `_vllm_is_uva_offloaded` to change the Triton expert-assignment strategy for host-resident
    weights. A mixed-placement tensor should set or extend these rather than bypass them.
    Caveat: `device_loading_context` decides "replaced" from the marker on the `Parameter`, but
    `replace_parameter` keeps the `Parameter` object and only rebinds `.data`. The marker survives
    and the re-offload does not run, so a grown, repacked tensor can silently stay in HBM. Hook
    `replace_parameter` itself, or re-place by checking the storage.
  - Two working integrations exist, both verified on GH200:
    1. A count mode inside `UVAOffloader`: `--cpu-offload-moe-counts`, with the budget from
       `--cpu-offload-gb`. `place` runs from `wrap_modules`, and `finalize` from `post_init`.
       It is pure Python and touches no core file.
    2. A separate `--moe-offload-*` family: a hook after `RoutedExperts` `create_weights`, a
       context manager around each `process_weights_after_loading`, and a native C++ allocator.

    Option 1 needs fewer options and no build.
- **Keeping placement through `process_weights_after_loading`.** `replace_parameter`
  (`model_executor/utils.py`) copies the result into the existing storage when it fits, which
  keeps the placement. That covers BF16 and FP8 block on Triton, and FlashInfer CuTe-DSL
  interleaving. It rebinds `.data` when the result is larger (Humming padding) or for online
  quantization (meta device). Hooks that worked:
  - In the rebind branch, give the new tensor a placed copy with the same per-expert mask
    (`place_like`). Reject results that are not expert-major with the same number of experts.
  - After all processing, re-bind ranges whose slab size changed through a same-size in-place
    repack.
  - Then fail loading if any kernel weight is no longer in placed memory. Alternatively, compare
    `torch.accelerator.memory_allocated()` before and after each `process_weights_after_loading`:
    growth beyond max(64 MiB, 25 % of the layer's placed bytes) means the kernel kept a hidden
    GPU copy.
- **Per-format notes (SM90, verified end to end on GH200):**

  | Format (example model) | Default MoE kernel | What offload needs |
  |---|---|---|
  | BF16 (Qwen3-30B-A3B) | FlashInfer CuTe-DSL or Triton, depending on version | Nothing extra; CuTe-DSL reads ATS memory without registration, Triton needs `cudaHostRegister` |
  | FP8 block (Qwen3-30B-A3B-FP8, Qwen3.5-122B-A10B-FP8) | Triton, because DeepGEMM often does not build against NGC torch | `cudaHostRegister`. Block scales are smaller than a page and stay in HBM. `--moe-backend flashinfer_cutlass` is slower (bs1 180 vs 267 tok/s) and numerically different, so it is no workaround. |
  | GPTQ/AWQ int4 (Qwen3-30B-A3B-GPTQ-Int4) | Humming WNA16, ahead of Marlin | Re-place the padded results (`replace_parameter` rebinds). **Humming MoE is nondeterministic**: two runs with offload off gave perplexity 5.146413 and 5.149918, so compare greedy text and run `off` twice before blaming offload |
  | MXFP4 (gpt-oss-20b) | triton_kernels `matmul_ogs` | Check first whether the target already routes the swizzled tensors through its replace path: recent vLLM (`store_params_in_triton`) installs them with `replace_parameter` and makes the triton_kernels tensors share the parameter storage, so a `replace_parameter` hook covers MXFP4 with no format-specific code (verified: identical output, placement equal to the oracle). Otherwise: the weights are not `nn.Parameter`s: they live in triton_kernels `Tensor` objects (`obj.storage.data`) in the swizzled Hopper value layout. That layout is still dense and expert-major (a transposed view, e.g. w13 `(32, 5760, 1440)` with strides `(8294400, 1, 5760)`), so the generic placement applies. Find every layer attribute with `.storage.data` whose first dim is E, place it, check it with `torch.equal`, and swap it in. numa only (egm gave garbage). The `triton_kernels` package must match the vLLM commit (below). Count capture needs `--moe-backend triton_unfused` |

  Hybrid attention + Mamba MoE models (Qwen3.5) need `max_num_seqs` within the Mamba cache
  block count (one block per sequence) and `language_model_only` for text-only runs.
  Fused shared-expert slots (global id ≥ number of logical experts) are used by every token, so
  keep them in HBM.
- **`triton_kernels` version (MXFP4 / gpt-oss).** vLLM loads `triton_kernels` from
  site-packages when it is installed, and falls back to its vendored copy
  (`vllm/third_party/triton_kernels`) only when it is not. Base images (NGC PyTorch containers)
  can ship a newer `triton_kernels` whose API this vLLM does not speak. gpt-oss then fails
  **with offload off**, in weight processing: `_swizzle_mxfp4` →
  `make_default_matmul_mxfp4_w_layout` → `HopperMXValueLayout` asserts
  `mx_axis in [-1, -2]` (vLLM passes `1`). It is not a missing `matmul_ogs`.
  - **Diagnose.** vLLM's CUDA path expects the `(layout_class, kwargs)` API of triton v3.5.1 /
    v3.6.0, where `make_default_matmul_mxfp4_w_layout` returns
    `HopperMXValueLayout, {"mx_axis": ...}`. Newer versions return a layout instance.
    `vllm.utils.import_utils.get_triton_kernels_version()` reports which API generation vLLM
    detected ("3.5.1", "3.6" or "3.8"). Print the loaded `triton_kernels.__file__` and
    `triton.__version__` in the environment check.
  - **Fix without touching the base image.** Try matching tags first, then the vendored copy:
    1. `pip install --no-deps --target tk/<tag>
       "triton_kernels@git+https://github.com/triton-lang/triton.git@<tag>#subdirectory=python/triton_kernels"`
       for `<tag>` = `v3.6.0`, then `v3.8.0`, and put `tk/<tag>` first on `PYTHONPATH`.
    2. Otherwise alias the vendored copy before vLLM is imported:
       `sys.modules["triton_kernels"] = vllm.third_party.triton_kernels`.

    Check each candidate with a small `_swizzle_mxfp4` on random `(E, N, K/2)` /
    `(E, N, K/32)` uint8 tensors on the GPU before loading the model. Both routes ran gpt-oss
    end to end with offload: the vendored alias in one implementation, and tag `v3.6.0` (with
    the container's triton 3.8.0) in another.
  - Report the chosen package in the plan and results, since it changes which kernels run.
- **Whole-tensor UVA offload is a no-op for MXFP4 at some vLLM commits.** It logs "Total CPU
  offloaded" at construction, but the MXFP4 swizzle rebinds the parameters to new GPU tensors,
  and `device_loading_context` does not re-offload them. Model memory and speed equal `off`.
  Check "Model loading took ... GiB" and the Grace-node pages before using it as a baseline.
- **Expert parallel and EPLB** (`--enable-eplb`, `vllm/distributed/eplb/`) remap expert ids, and
  EPLB also moves expert weights between physical slots at runtime
  (`rebalance_execute.py::rearrange_expert_weights_inplace`), so a per-slot placement goes stale
  after a rebalance. Decide in the design whether EPLB is unsupported with offload, or the
  placement follows the moved experts.
- **Count data.** `--enable-return-routed-experts` (`fused_moe/routed_experts_capturer.py`)
  captures routing decisions and can be a source for a count file. Its layer ids are
  transformer block indices and its expert ids are global, which is a good count-file
  convention.
  - Drop ids ≥ the number of logical experts (fused shared experts).
  - For a model that does not fit in HBM, collect counts with the existing whole-tensor
    offload on.
  - Monolithic MoE kernels may not support capture (gpt-oss needs `triton_unfused`).
- **Options** are dataclass fields in `vllm/config/*.py` exposed through
  `vllm/engine/arg_utils.py`.

## SGLang — https://github.com/sgl-project/sglang

- **Layer.** `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` defines `FusedMoE`.
  `layers/quantization/unquant.py::UnquantizedFusedMoEMethod.create_weights` allocates
  `w13_weight` `(E, 2*I or I, H)` and `w2_weight` `(E, H, I)`, as in vLLM.
- **Runners.** `--moe-runner-backend` (`auto`, `triton`, `deep_gemm`, `flashinfer_*`, `cutlass`,
  `marlin`, `humming`, `aiter`, ...), implemented in `layers/moe/moe_runner/`. Find the one the
  target model actually uses. DeepEP is a token dispatcher (`--moe-a2a-backend`), not a runner.
- **Existing offload is not zero-copy.** `--cpu-offload-gb` (`srt/layers/offloader.py`,
  `OffloaderV1`) keeps weights in pinned host memory but copies them to the GPU on every forward
  pass; `OffloaderV2` (`--offload-group-size`, `--offload-num-in-group`,
  `--offload-prefetch-step`, `--offload-mode`) prefetches. Treat the options and plumbing as
  reusable, but the memory path is new (closest to archetype C).
- **MoE-specific features to check:**
  - Paged Experts (`--enable-paged-experts`, `--paged-experts-num-resident`,
    `--paged-experts-host-memory-gb`, `layers/moe/paged_experts/`): K experts per layer in a GPU
    slot table, the rest paged from pinned host memory. Closest in spirit to this skill; its
    resident set could be seeded from the count file. Note its supported runners and GPU count.
  - KTransformers integration (`--kt-weight-path`, `--kt-method`, `--kt-num-gpu-experts`, ...,
    `layers/moe/kt_ep_wrapper.py`): cold experts are computed on the CPU (archetype B).
- **Options** are fields in `python/sglang/srt/arg_groups/fields/*.py` (moved out of
  `server_args.py`).

## llama.cpp — https://github.com/ggml-org/llama.cpp

- **Tensors.** `blk.N.ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, or a fused
  `ffn_gate_up_exps` (`src/llama-arch.cpp`). In ggml order, `ne[2] = n_expert` is the slowest
  dimension, so each expert is a contiguous slab. The kernel op is `mul_mat_id`.
- **Existing offload (archetype B).** `-ot` / `--override-tensor`, `-cmoe` / `--cpu-moe` and
  `-ncmoe` / `--n-cpu-moe` (plus `-otd`, `-cmoed`, `-ncmoed` for a draft model) put `exps`
  tensors in CPU buffers. Small batches (decode) then run on the CPU. With op offload (on by
  default, `--no-op-offload` disables it), batches of at least `GGML_OP_OFFLOAD_MIN_BATCH`
  tokens (default 32) upload the host weights and run on CUDA. On a discrete GPU, which GH200
  is, the CUDA backend never computes in place on a host buffer. So the GH200 approach (compute
  on the GPU, storage on the CPU, no copy) needs a buffer type the CUDA backend accepts that is
  backed by CPU memory.
- **`--moe-cache-mib N`** (default 0, off) and `--moe-cache-cpu-share F`
  (`src/llama-moe-cache.{h,cpp}`) keep recently used experts of host-resident MoE layers in a
  per-GPU device cache, upload misses, and compute a share of misses on the CPU. It is the
  closest existing mechanism: study it for reuse and define how the two interact.
- **`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`** makes CUDA buffers use `cudaMallocManaged`, which is
  relevant to the `uvm` backend on GH200.
- **`--fit` (Ground rule 4).** `-fit` / `--fit [on|off]` is on by default (with `--fit-target`,
  `--fit-ctx`, `--fit-print`; code in `common/fit.{h,cpp}`). It sizes the GPU allocation
  automatically and itself adds `exps` overrides to the CPU buffer type to make the model fit.
  It refuses to fit when the user already set tensor buffer overrides (logging
  `tensor_buft_overrides already set by user` and continuing unfitted). So a GH200 option built
  on `-ot` silently disables `--fit`; make `--fit` account for the placed experts instead, so
  the default launch keeps working.
- **Hook points.** Buffer allocation (`ggml_backend_alloc_ctx_tensors_from_buft`,
  `ggml_backend_buft_alloc_buffer`, and `ggml_backend_dev_buffer_from_host_ptr` for mmap),
  or a new buffer type, plus the `mul_mat_id` path. Options are in `common/arg.cpp`.

## Hugging Face transformers — https://github.com/huggingface/transformers

- v5 stores experts as fused 3-D parameters, for example `MixtralExperts` in
  `models/mixtral/modeling_mixtral.py` with `gate_up_proj` `(E, 2*I, H)` and `down_proj`
  `(E, H, I)`, E leading. The kernel is chosen by `@use_experts_implementation`
  (`integrations/moe.py`: eager, `grouped_mm`, `batched_mm`). v4.x used an `nn.ModuleList` of
  per-expert MLPs, where placement is per tensor and no mixed range is needed. Check the version
  you have.
- `accelerate`'s `device_map` / `max_memory` offload moves weights to the execution device on
  each forward (`AlignDevicesHook.pre_forward`). That is a different mechanism, but its plumbing
  may still be the natural place to express the placement inputs.

## Megatron-LM / Megatron-Core — https://github.com/NVIDIA/Megatron-LM

- Look at `TEGroupedMLP` in `megatron/core/transformer/moe/experts.py`. By default each local
  expert is its own parameter (`linear_fc1.weight{i}`), so placement is per tensor. With
  `moe_single_grouped_weight` it is one Transformer Engine `GroupedTensor`; check its layout.
  Older releases' `GroupedMLP` concatenated experts along a non-leading dimension, so per-expert
  slabs were not contiguous.

## DeepSpeed-MoE — https://github.com/deepspeedai/DeepSpeed

- `deepspeed/moe/experts.py` holds per-expert modules (`nn.ModuleList`), so placement is per
  tensor.

## KTransformers — https://github.com/kvcache-ai/ktransformers

- CPU/GPU heterogeneous MoE: hot experts on the GPU, cold experts computed on the CPU with
  AMX/AVX kernels, NUMA-aware (archetype B). Also integrated into SGLang through `--kt-*`.

## Unknown or custom repos

Search for `num_experts`, `n_routed_experts`, `experts`, `topk`, `router`, `gate`,
`grouped_gemm`, `fused_moe` and `moe_align`. Then trace from the forward pass back to where the
weights are allocated.
