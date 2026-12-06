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
  block layouts, padding on ROCm); only the plain Triton path keeps the loaded tensors. The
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
  - `uva`: `--cpu-offload-gb` and `--cpu-offload-params` (select parameters by name segment,
    e.g. `experts.w2_weight`). `vllm/model_executor/offloader/uva.py` copies parameters to pinned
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
- **Expert parallel and EPLB** (`--enable-eplb`, `vllm/distributed/eplb/`) remap expert ids, and
  EPLB also moves expert weights between physical slots at runtime
  (`rebalance_execute.py::rearrange_expert_weights_inplace`), so a per-slot placement goes stale
  after a rebalance. Decide in the design whether EPLB is unsupported with offload, or the
  placement follows the moved experts.
- **Count data.** `--enable-return-routed-experts` (`fused_moe/routed_experts_capturer.py`)
  captures routing decisions and can be a source for a count file.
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
