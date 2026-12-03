# Where MoE expert weights live in common targets

These are starting points for Phase 2 recon. The projects refactor often, so confirm every path,
class name and shape with `grep` against the checked-out commit before relying on it. Record
what you actually find in `MOE_OFFLOAD_PLAN.md`.

## vLLM — https://github.com/vllm-project/vllm
- Look at `vllm/model_executor/layers/fused_moe/` for the `FusedMoE` layer and its quant
  methods (for example `UnquantizedFusedMoEMethod`).
- In `create_weights`, the expert params are typically `w13_weight` with shape
  `(E, 2*I, H)` (gate and up fused) and `w2_weight` with shape `(E, H, I)`. E is the leading
  dimension, which is what the offload needs.
- Quantized methods add per-expert scale tensors such as `w13_weight_scale`. Their
  `process_weights_after_loading` may repack or reallocate the weights, which is the classic
  place where placement gets lost.
- vLLM already has `--cpu-offload-gb`, which offloads weights to pinned CPU memory through UVA.
  Study how it is plumbed, and keep it working.
- Expert parallel and EPLB remap expert ids, so check the interaction.

## SGLang — https://github.com/sgl-project/sglang
- Look at `python/sglang/srt/layers/moe/` (for example `fused_moe_triton/`). The structure is
  similar to vLLM, with `w13_weight` and `w2_weight` shaped `(E, ...)`.
- There are several MoE runners and backends (Triton, DeepEP, FlashInfer/CUTLASS). Find the one
  the target model actually uses.

## llama.cpp — https://github.com/ggml-org/llama.cpp
- Expert tensors are 3-D: `blk.N.ffn_gate_exps`, `ffn_up_exps` and `ffn_down_exps`. In ggml
  order, `ne[2] = n_expert` is the slowest dimension, so each expert is a contiguous slab.
- The existing `--override-tensor` / `-ot` option can put `exps` tensors in CPU buffers, but
  then the CPU computes them. The GH200 approach keeps the computation on the GPU and only moves
  the storage.
- Hook points: the CUDA backend buffer allocation, or a new buffer type, plus the
  `mul_mat_id` path.

## Hugging Face transformers — https://github.com/huggingface/transformers
- Older Mixtral and Qwen-MoE code uses an `nn.ModuleList` of per-expert MLPs. Each expert is a
  separate tensor, so the offload is a per-tensor placement and no mixed range is needed.
- Newer versions move toward fused 3-D expert parameters (for example `gate_up_proj` and
  `down_proj` with E leading). Check the version you have.
- `accelerate`'s `device_map` / `max_memory` offload copies weights to the GPU on each forward
  pass. That is a different mechanism; don't confuse the two.

## Megatron-LM / Megatron-Core — https://github.com/NVIDIA/Megatron-LM
- Look at `GroupedMLP` and `TEGroupedMLP` under `megatron/core/transformer/moe/`.
- In some versions, `GroupedMLP` stores the experts concatenated along a *non-leading*
  dimension, so per-expert slabs are not contiguous. If so, use the per-expert parameter
  variant, or design a relayout, and flag it in the design.

## DeepSpeed-MoE — https://github.com/deepspeedai/DeepSpeed
- `deepspeed/moe/experts.py` holds per-expert modules, so placement is per tensor.

## Unknown or custom repos
Search for `num_experts`, `n_routed_experts`, `experts`, `topk`, `router`, `gate`,
`grouped_gemm`, `fused_moe` and `moe_align`. Then trace from the forward pass back to where the
weights are allocated.
