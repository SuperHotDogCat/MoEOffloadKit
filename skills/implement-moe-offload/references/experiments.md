# Running the experiments: probes, end-to-end runs and measurements

How to sequence and design the GH200 experiments in Phases 1 and 5 so that each round trip
answers a question and none misleads. Every lesson here comes from a real implementation that
went wrong first. Read it before writing the first GH200 script.

## 1. Probe first? Yes, for mechanisms, but never as the last word

A **probe** is a small standalone script, outside the target software, that tests one mechanism:
can torch wrap this memory, can the kernel read it, does the page stay put, how fast is it.

**Probe first** when the design depends on a mechanism nobody has verified on this machine. It
costs one round trip, and a "no" changes the design before any code is written. Good examples:
- **Allocation, wrapping, reads, accounting.** A 60-line probe ran: allocate a placed range, wrap
  it with DLPack, CPU→placed copy, GPU read and matmul, `move_pages` residency, `cudaMemGetInfo`
  delta, deleter ran, read bandwidth per node. It passed on all counts, which justified a
  pure-Python allocator with no native build.
- **Pointer acceptance per kernel family.** Test Triton's launcher, TMA and CUTLASS on each
  memory kind (numa, numa + `cudaHostRegister`, egm) before choosing the backend.
- **Bisecting an anomaly.** When pages moved, a probe checked residency after each step in turn:
  CPU write, H2D, D2H, D2D, matmul, register, Triton read, idle, repeated 10 times. The Triton
  read was the only mover. A second probe tried each candidate fix (`cuMemAdvise` variants), and
  a third tested the alternative allocator. Each took one round trip and replaced guessing.

**But a probe can only refute; it cannot confirm a design.** Every probe in these runs that
"passed" and was then trusted alone missed something the end-to-end run found:
- A VMM probe showed the allocator was *feasible*. Its bandwidth numbers were launch-bound, so it
  missed that Grace reads were 4× slower. The implementation was built, then rejected after e2e.
- Probes used matmul and `copy_`, not Triton. The Triton pointer check ("cpu tensor?") only
  appeared when the FP8 model ran e2e.
- A short e2e generation found 0 misplaced pages with page-granular boundaries. Repeated Triton
  reads in a probe moved pages 8–10 times out of 10.

Rules that follow:
1. **Use the real kernel family in the probe.** If the target runs Triton MoE kernels, read
   placed memory with a Triton kernel, not only with `copy_` or cuBLAS.
2. **Repeat.** Migration and caching effects need repeated access. Run at least 10 iterations and
   check every page after each one, not only once at the end.
3. **Check per page, before and after every step**, and report the step at which a page moved,
   its offset and both nodes. Totals hide 1 % misplacements.
4. **Run a quick e2e for every target format in the first e2e round** (BF16, FP8, int4, MXFP4...),
   even before tuning. Format-specific failures (pointer checks, repacks that reallocate, kernel
   packages broken in the container) appear only there, and each costs a round trip if found one
   format at a time.
5. **Gate design decisions on e2e numbers**, not probe numbers: decode tok/s on held-out
   prompts and correctness against `off`.
6. **Keep rejected designs**, as a file such as `numa_memory_vmm_D13.py.txt`, with the numbers
   that rejected them, so nobody retries them blind.

## 2. Measuring memory placement

- **The load-time check is necessary, not sufficient.** Re-check every placed page **after
  serving**, at the end of the e2e script (`move_pages` over each range), and record
  `misplaced / total pages` in the result. In one run, this check was what proved the 2 MiB
  block fix: 0 of 1.77 M pages moved.
- Pinning status: `VmPin` in `/proc/<pid>/status`. On ATS, `cudaHostRegister` leaves it at 0.
- Zone layout and free pages per zone: `/proc/zoneinfo`. Use them before blaming pinning or
  compaction for moved pages. In one run, the suspicion "pinning migrates pages out of
  ZONE_MOVABLE" was wrong.
- `cudaMemGetInfo` lags after HBM-node pages are freed. Report the number; don't assert on it
  right after a free.

## 3. Measuring bandwidth

- **Use a kernel read, not a copy.** `copy_` / `cudaMemcpy` of pageable memory runs on the copy
  engine at about 380 GB/s *whatever node the pages are on*, so it shows no HBM vs Grace
  difference. Read with a kernel, for example `t.sum()` or a Triton load loop, over at least
  hundreds of MiB.
- **Avoid launch-bound sizes.** Small buffers measure launch latency. Size the buffer so that one
  pass takes milliseconds, and time with CUDA events over several passes after a warm-up.
- Reference numbers on GH200 480GB: HBM about 2800–3700 GB/s, Grace via ATS (numa) about
  360–370 GB/s, egm `HOST_NUMA` about 90 GB/s.

## 4. Correctness

- **Compare against `off` with greedy text, perplexity and per-token logprobs.** With identical
  kernels every logprob delta should be 0, which was the case for BF16 and FP8.
- **Run `off` twice first** when a kernel may be nondeterministic. Humming int4 MoE gave
  different perplexities in two `off` runs. Without that control, the difference would have been
  blamed on offload.
- **Check the placement against the oracle** (`plan_placement.py`) in every layer, and run a
  negative test: a shifted or wrong count file must be rejected at load.

## 5. Performance

- **The counts must come from the workload's domain.** At 50 % of experts in HBM, the hit rate
  was:
  - 0.909 on the calibration half of a corpus;
  - 0.906 on its held-out half;
  - 0.497 on four generic prompts, no better than random.

  On the generic prompts, decode speed fell to the whole-tensor baseline. Time on **held-out
  in-domain prompts**, and report the hit rate of the timed prompts next to the speed. An
  in-sample oracle (counts of the timed prompts) gives the upper bound.
- **Baselines at the same budget**, every one (Ground rule 8). Check in each baseline's log that
  it actually offloaded (the vLLM `--cpu-offload-params` path trap in `frameworks.md`).
- **Report the effective budget.** With 2 MiB placement units, small experts offload less than
  requested, which also changes the KV-cache size. Compare at equal *effective* HBM, or say that
  the budgets differ.
- **Models larger than HBM** are the real use case. Include at least one if the user has one;
  there, the baseline is the existing offload, not `off`.
- Measure batch 1 and at least one larger batch. Larger batches touch more experts per step and
  become bound by Grace bandwidth sooner.

## 6. Round-trip hygiene (`--interactive`)

- **Keep full logs.** A build script that kept only `tail -n 200` lost the compiler error. Write
  the full log to `results/`, and print an extracted error summary at the end.
- **Use incremental builds** (persistent build directory, `-k 0`) and install optional extensions
  separately, so one failing extension (DeepGEMM against an NGC torch) doesn't block the rest.
- **Make scripts re-runnable in parts**, for example with `RUNS="on uva_whole_tensor"` and
  `SKIP_UNIT=1`, so a fix needs only the affected runs.
- **When a log message changes, update the comparison script in the same commit.** A stale
  search string produced false "FAIL" lines.
- After each round, record the numbers and the conclusion in the plan file. Write down a
  decision (D-number) whenever the design changes, with the evidence and the rejected
  alternative.
