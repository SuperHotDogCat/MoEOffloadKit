# CUDA

CUDA idioms for the design rules. Host code is C++, so read
[cpp.md](cpp.md) first; this file adds what the device, streams and memory
spaces change.

## Follow the repository first

GPU codebases settle their hardest choices (memory, streams, error checking)
once, and a change that brings its own breaks the invariants the rest relies
on. Before writing code, find and follow the repository's own choices:

- **Rules.** Its own skill, `CLAUDE.md`, contributing guide and review comments
  win over this file.
- **Toolchain.** The CUDA version, target architectures
  (`CMAKE_CUDA_ARCHITECTURES`, `-gencode`, `TORCH_CUDA_ARCH_LIST`), host
  compiler and the `nvcc` flags in the build. Do not use an API or intrinsic the
  oldest supported toolkit or architecture lacks, unless the change raises that
  floor on purpose and says so.
- **Host framework.** Whether the code is standalone, a PyTorch or JAX
  extension, or built on a library (CUTLASS, CUB, Thrust, NCCL). A framework
  owns the device, the current stream and the allocator: use its
  (`at::cuda::getCurrentCUDAStream()`, `c10::cuda::CUDAGuard`, the caching
  allocator, `C10_CUDA_CHECK` / `TORCH_CHECK` in PyTorch) instead of raw
  runtime calls that bypass it.
- **Conventions.** The existing error-check macro, stream and event wrappers,
  memory wrappers, launch helpers, kernel file layout, and how kernels are
  tested and benchmarked. Copy the closest existing kernel and its test, and
  reuse its helpers instead of adding a parallel set.

The idioms below are defaults for what the repository leaves open. Where they
conflict with an established convention, follow the convention; if that
convention violates a design rule, do not extend it (rule 11): note it in the
`Design` section and propose the change separately.

## Declaring and enforcing a public interface

- Kernels are implementation. Keep `__global__` and `__device__` code in `.cu`
  files (or a `detail` header included only by them) and expose host functions
  that take typed arguments and a stream. Public headers stay host-only, so a
  caller compiles without `nvcc` and never chooses a launch configuration.
- Keep host-side decisions (planning, placement, tiling, which kernel to run)
  in plain C++ with no CUDA calls, as the functional core
  ([functional-core.md](functional-core.md)); the CUDA layer is the shell that
  applies the plan. The core then runs and tests without a GPU.

## Size cues

A size limit is a cue to ask rule 5, not a reason to split. For kernels, add
the resource report (`-Xptxas -v`, or `--resource-usage`) to the size cues:
growing registers, spills or shared memory are a sign a kernel does too many
things, as is a long list of template or runtime flags selecting code paths.

## Idioms

- **Types first.** See [types-and-data.md](types-and-data.md).
  - *Memory spaces.* Give device, pinned host and managed memory distinct
    types (a device span or pointer wrapper tagged by space, or the
    repository's tensor type), so host code cannot dereference a device
    pointer and a pageable buffer cannot be passed where an async copy needs
    pinned memory.
  - *Identifiers.* A strong type for a device ordinal, not a bare `int`.
  - *Proof of readiness.* Model a buffer that is in flight as a different type
    from one that is ready, and produce the ready type only after waiting on
    the event that ends its writes. A consumer that takes the ready type
    cannot read a buffer still being written.
  - *Launch configuration.* Compute grid, block and shared-memory size in one
    function from the problem shape and device properties, and validate it
    before launch, instead of literals at each call site.
- **Errors.** Check every runtime and driver call, and check each launch
  (`cudaGetLastError` after it), with the repository's macro; the message names
  the call and the operands. Kernel faults arrive asynchronously, at a later
  sync, so do not report them as an error of the call that observed them.
  Sticky errors (an illegal address) leave the context unusable: fail loudly
  and do not retry in-process. Use `compute-sanitizer` or
  `CUDA_LAUNCH_BLOCKING=1` to localize a fault, never as the fix.
- **Streams and ordering.** Pass the stream explicitly into every function
  that enqueues work, and do not use the legacy default stream implicitly.
  Express cross-stream dependencies with events (`cudaStreamWaitEvent`), not
  `cudaDeviceSynchronize`; synchronize the host only at the boundary that
  needs the result. Whoever owns a buffer keeps it alive until every stream
  that uses it has finished with it (stream-ordered `cudaFreeAsync`, a
  recorded event, or the framework's `recordStream`).
- **Resources.** Wrap streams, events, graphs and device, pinned and managed
  allocations in move-only RAII types, reusing the repository's wrappers.
  Free on the device that allocated (a device guard in the destructor). Do not
  own CUDA resources in static or global objects, because their destructors run
  after the runtime may have shut down.
- **Memory placement is policy.** Which memory kind holds data (device,
  pinned, managed, system memory reached over a coherent link, a NUMA node) and
  when it moves is configuration and planning (rule 6), applied by one
  mechanism. Kernels take the memory they are given and do not choose it.
- **Testing.** Give each kernel a simple CPU reference as its contract and
  compare against it over edge shapes (empty, one element, non-multiples of the
  block size, the largest supported size), with tolerances justified by the
  arithmetic. Run `compute-sanitizer` (memcheck, racecheck, synccheck) in CI or
  before handing back. Keep benchmarks separate from correctness tests.
- **Unsafe code.** Device code has no bounds checks. Validate shapes, strides,
  alignment and sizes once on the host, at the launch boundary, guard each
  index in the kernel, and write the invariant a kernel relies on (alignment,
  no aliasing, a size multiple) next to it.
