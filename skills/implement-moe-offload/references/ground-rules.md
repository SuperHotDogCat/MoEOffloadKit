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
   **BF16, FP8 and MXFP4 are the required minimum**, whatever else the user picks. The work is
   complete only when all three pass the end-to-end checks (SKILL.md, Phase 5, "Required
   formats"). They take different paths: plain weights, small scales with a pointer-checking
   Triton kernel, and packed weights swizzled into a separate kernel package. Each broke in a way
   the others did not.
   Kernels also differ in what memory they accept. Triton validates every pointer with the
   driver and rejects unregistered mmap memory, while CuTe-DSL, CUTLASS and cuBLAS read it as is.
   Some kernel packages keep weights outside the framework's parameters (triton_kernels
   `Tensor.storage.data` for MXFP4). So the per-method list needs one more column: which kernel
   runs on SM90 by default, and what it requires of the memory (`references/frameworks.md`).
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
   Order the release after the GPU work. The GPU reads the memory asynchronously, so the one
   release path must wait for queued kernels before unmapping, and must defer while a CUDA graph
   is captured. One implementation crashed with an illegal memory access in its leak test until
   it did. A silent misplacement also counts as an error: check page residency at load and
   offer the same check after serving.
6. **Reuse before adding.** Prefer existing options, config fields, allocators, loaders,
   logging, error macros and test infrastructure over new ones. Add a new option or mechanism
   only when nothing existing fits, and record in the design why reuse was not possible.
   Stating the rule is not enough. In one run it was in place and the design still added seven
   options beside existing ones that meant the same thing. A run that went option by option
   added two. Do it option by option:
   - **Reuse table.** List the target's existing budget, CPU-offload, expert-cache and loading
     options (Phase 2, item 7), including every option the user named. Give each a row in the
     design with one outcome:
     - reused, with its new meaning under offload (llama.cpp's `--moe-cache-mib` becomes the
       budget);
     - composes, with how (`--n-cpu-moe` and `-ot` layers stay on the CPU and are not placed);
     - has no effect with offload, with the warning the user sees (it is never silently
       ignored);
     - incompatible, with the error.
   - **Justify each new option** by naming the existing options it could not be, and state the
     total number of new options.
   - **One value, no option.** An option needs at least two meaningful values in this build.
     With only the `numa` backend built there is no backend option; with the rounding rule fixed
     as a named constant there is no rounding option.
7. **Support multiple GPUs where feasible.** If the target runs with tensor, expert or pipeline
   parallelism, make offload work there too: each rank places its own (local) experts, on its
   own GPU's nearest CPU NUMA node, with the budget meaning per GPU unless the target's
   conventions say otherwise, and placement computed identically on every rank. If a
   multi-GPU mode cannot be supported in this change, make the combination fail at startup
   with a clear message, and say so in the report.
8. **Measure with real counts and against every existing offload mode.**
   - **Real counts.** In recon, find out whether the target already records router decisions:
     an expert-selection trace (llama.cpp's MoE cache trace, `LLAMA_MOE_CACHE_TRACE`), router
     logging, expert-load statistics for EP balancing, or a profiling hook. If it does, write a
     small converter to the count-file format. Collect counts on a calibration text, and
     separately on an evaluation text for a held-out hit rate.
   - **Why.** In one run, real counts decoded 17-26% faster than synthetic counts at the same
     budget, which is more than any design difference between implementations. With synthetic
     counts, the benchmark doesn't describe real routing, and the report must say so.
   - **Same domain.** Real counts only help on the workload they describe. In a vLLM run:
     - at 50 % of experts in HBM, counts from half of a corpus gave a 0.906 hit rate on the
       held-out half, and decode was +86 % / +118 % over whole-tensor offload at batch 1 / 32;
     - the same counts gave 0.497 on four generic prompts, no better than random, and decode
       speed fell to the whole-tensor level.

     Time on held-out prompts from the same domain as the counts, and report their hit rate
     next to the speed.
   - **Baselines.** Benchmark every existing offload mode at the same total HBM as one offload
     budget, at one sequence and at least two larger batch sizes, not only the plain CPU-offload
     flag. In llama.cpp that is `--cpu-moe`, `--n-cpu-moe N` tuned to the same HBM, and
     `--cpu-moe --moe-cache-mib` with the same budget. An expert cache can tie static placement
     at some batch sizes (it did at 8 sequences), and the user needs to know that. Check each
     baseline's log to confirm it really offloaded: in vLLM, a `--cpu-offload-params` filter
     that did not match the real parameter path offloaded nothing, without any error.
   - **Equal effective budgets.** When rounding to the allocation granularity keeps more in HBM than
     requested, compare at equal effective HBM, or report the difference and the KV-cache sizes.
