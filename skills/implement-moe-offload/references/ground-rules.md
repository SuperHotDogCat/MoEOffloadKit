# Ground rules for MoE offload implementations

These apply in every phase of the `implement-moe-offload` workflow. SKILL.md lists them in
short; this file gives the reasoning and the specifics. Read it before Phase 2, and come back
to the matching rule whenever a phase cites it.

These come from where MoE offload implementations actually go wrong. Each one has a matching
step in the phases below.

1. **Classify the target, then decide from the whole repository.** Serving systems fall into
   three archetypes: (A) CPU offload exists and the GPU already computes on host memory, so
   replacing the tensor memory is enough; (B) CPU offload exists but the CPU computes the
   offloaded ops, so replace the memory and either hook the existing offload path (if moving
   execution back to the GPU is easy) or add a new option (if it is not); (C) no CPU offload,
   so execution is always on the GPU and replacing the MoE tensors' memory is usually all that
   is needed. Read `references/repo-archetypes.md`. The archetype is a starting hint: confirm
   the integration path against how loading, quantization, parallelism and options actually
   work in this repository.
2. **Offload during model load.** Place expert weights at allocation time, while the model is
   loading. Many models do not fit in HBM at all, so allocating on the GPU first and moving
   afterwards overflows before the offload ever runs. The same goes for temporary load-time
   buffers (full-tensor staging, dequantize-then-requantize, repack scratch): check the peak
   HBM *during* load, not only after it.
3. **Quantization methods may reallocate weights.** Some quantized MoE methods allocate new
   buffers shaped for their kernel after loading (repacking, permutation, a kernel-specific
   layout), which silently drops the placement. vLLM's Humming backend
   (https://github.com/vllm-project/humming, a JIT-compiled quantized GEMM/MoE kernel library,
   preferred over Marlin on SM90) is one example: it converts, may requantize and pads `w13`/`w2`
   and their scales after loading, replacing them with newly allocated tensors. In some targets
   even unquantized backends re-lay out weights (vLLM's AITER and FlashInfer paths). List every such
   method the target has, and **ask the user which ones to support** before hooking them all:
   each hook is work and risk, and the user may need only one format. A method that is not
   supported must fail loudly (or log clearly and disable offload) when combined with offload,
   never silently put everything back in HBM.
4. **Default settings keep working.** Some features become unusable or incompatible with
   offload. When the conflict is real, the user's goal decides, so **list the conflicts and ask
   the user** which way to go. But the default configuration must keep working: a user who adds
   only the offload options should not also have to turn off features that are on by default
   (for example, having to pass `--fit off` in llama.cpp because `--fit` is on by default would
   be a poor result; note that `--fit` already skips fitting when tensor buffer overrides such
   as `-ot` are set, so building on `-ot` disables it silently). Make default-on features account for the offloaded memory, or adapt
   automatically, unless the conflict is serious. If a serious conflict forces a change to
   default behavior (a default-on feature must be disabled when offload is active), report it
   to the user explicitly, in the design and in the final report, and make the software say so
   at startup with a message naming the feature and why.
5. **Make leaks and errors easy to detect.** Offload exists to use memory well, so a leak or a
   silent misplacement defeats it. Give every allocation exactly one owner and one release path
   (a custom deleter or RAII type), keep per-backend counters of bytes mapped and released, and
   assert at teardown that nothing is left. Check the return value of every system and CUDA
   call (`mmap`, `mbind`, `move_pages`, `cuMem*`, `cudaMemAdvise`, ...) through the target's
   error macro, or one small macro if it has none, with a message that names the call, its
   arguments (address, length, node, device) and `errno`/`strerror` or the CUDA error string.
   Read the man pages (`man 2 mbind`, `man 2 mmap`, `man 2 move_pages`, `man 3 numa`) and the
   CUDA driver API docs for each call's error cases, and handle or report each one rather than
   a generic "failed". Assert the invariants (alignment, coverage, no overlap, expected byte
   totals) where they are established.
6. **Reuse before adding.** Prefer existing options, config fields, allocators, loaders,
   logging, error macros and test infrastructure over new ones. Add a new option or mechanism
   only when nothing existing fits, and record in the design why reuse was not possible.
7. **Support multiple GPUs where feasible.** If the target runs with tensor, expert or pipeline
   parallelism, make offload work there too: each rank places its own (local) experts, on its
   own GPU's nearest CPU NUMA node, with the budget meaning per GPU unless the target's
   conventions say otherwise, and placement computed identically on every rank. If a
   multi-GPU mode cannot be supported in this change, make the combination fail at startup
   with a clear message, and say so in the report.
