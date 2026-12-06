# Backends for mixed-placement expert tensors on GH200

Each backend produces **one contiguous virtual range** that holds an `(E, ...)` expert tensor in
which each expert slab is backed by either GPU HBM or Grace CPU memory. The GPU kernel gets a
single pointer.

The snippets below are templates. They are written from the CUDA Programming Guide and Linux man
pages and have **not** been compiled here. Check the signatures against the installed headers,
because several CUDA memory APIs changed signature in CUDA 13. Check every return code.

## Contents
1. Common layout math and backend choice
2. `egm`: CUDA VMM with `CU_MEM_LOCATION_TYPE_HOST_NUMA`
3. `numa`: mmap + mbind over ATS (preferred)
4. `uvm`: cudaMallocManaged + cudaMemAdvise
5. Wrapping as a framework tensor
6. Loading weights into the placed buffer
7. Pitfalls checklist
8. Non-coherent fallback (PCIe systems)

---

## 1. Common layout math

```
slab_bytes  = prod(shape[1:]) * itemsize        # one expert
total_bytes = E * slab_bytes
gran        = allocation granularity (egm: query, usually 2 MiB; numa: page size, often 64 KiB on Grace)
```

- If `slab_bytes % gran == 0`, each expert can be placed on its own.
- Otherwise, use one of these:
  - Place **groups of experts** whose combined size is a multiple of `gran`, and accept coarser
    placement.
  - Pad the expert stride up to `gran`, but only if the kernel takes an expert stride argument.
    Triton fused_moe usually does; check the kernel.
  - For numa/uvm, page granularity is fine-grained enough that splitting at the nearest page
    boundary is usually acceptable. One expert may then straddle two placements. Which side
    gets the straddling page must be chosen explicitly (section 3).
  - This is why `numa` is the preferred backend: page granularity places almost every model per
    expert, while few models' slabs are 2 MiB multiples. See "Choosing the backend" below.

### Choosing the backend (the `auto` value): numa first, egm as fallback

`numa` places at the system page size, so it supports per-expert placement for almost every
model. EGM is mapped with 2 MiB pages, and in practice that is the granularity of `cuMemCreate`
and `cuMemMap`, so it supports per-expert placement only when every expert slab is a multiple
of that size, which few models satisfy. Prefer `numa` whenever the system allows it, and fall
back to `egm` per tensor otherwise:

```
egm_gran = max(MINIMUM granularity(DEVICE prop), MINIMUM granularity(HOST_NUMA prop))   # query it, do not hard-code it
page     = sysconf(_SC_PAGESIZE)

for each per-expert tensor T that will be placed (w13, w2, placed scales/zeros/biases):
    slab = prod(T.shape[1:]) * T.itemsize          # after TP/EP sharding and after any repack
    if numa viable (driver NUMA mode, HBM NUMA node, ATS):  backend[T] = numa   # page-level placement
    elif egm available and slab % egm_gran == 0:            backend[T] = egm
    elif egm available and kernel honors an expert stride:  backend[T] = egm, stride padded to egm_gran
    elif egm available:                                     backend[T] = egm, experts placed in groups
    else:                                                   backend[T] = uvm
```

- Use the slab size *after* sharding and repacking. The checkpoint shape may be aligned while the
  shard each rank actually allocates is not.
- Padding costs up to `egm_gran − 1` bytes per expert per tensor, which can be large for small
  experts. Grouping changes which experts are on the GPU. Both are reasons to prefer `numa`.
- If `numa` is not viable only because the driver is in CDMM, ask the user whether switching to
  NUMA mode is possible before falling back (section 3).
- Log the decision for every tensor and record it in the plan file.
- Placement is easiest when the GPU-resident experts are a prefix `[0, k)`. That needs only two
  mappings. Arbitrary sets work too, as one mapping per run of consecutive experts with the
  same placement.

## 2. `egm`: CUDA VMM with host-NUMA physical memory

The name follows the CUDA Programming Guide, which calls `HOST_NUMA` allocations on C2C
platforms "Extended GPU Memory (EGM)". On bare-metal GH200 it needs no special EGM mode, BIOS
setting or virtualization; it is not the hypervisor vEGM feature (`nvgrace-egm`). Note also that
EGM is not what gives C2C bandwidth: any host memory the GPU reads over C2C (the `numa` backend
included) gets it. What this backend adds is explicit, pinned placement in one VA range.

This is the most deterministic backend. Physical pages are pinned, and the driver never
migrates them.

```c
#include <cuda.h>

int dev = /* this rank's device */;
int numaId;
cuDeviceGetAttribute(&numaId, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev);   // nearest CPU node

CUmemAllocationProp gpuProp = {0}, cpuProp = {0};
gpuProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
gpuProp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;    gpuProp.location.id = dev;
cpuProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
cpuProp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; cpuProp.location.id = numaId;

size_t g1, g2;
// cuMemCreate sizes and cuMemMap offsets/sizes must be multiples of the MINIMUM granularity.
// RECOMMENDED is only a performance hint (may be larger): use it for the reservation alignment,
// never as the divisibility test, or tensors that EGM could place get rejected.
cuMemGetAllocationGranularity(&g1, &gpuProp, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
cuMemGetAllocationGranularity(&g2, &cpuProp, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
size_t gran = max(g1, g2);                         // chunk sizes/offsets must be multiples

CUdeviceptr base;
cuMemAddressReserve(&base, total_padded, gran, 0, 0);

for (each run [off, off+len) with placement p) {
    CUmemGenericAllocationHandle h;
    cuMemCreate(&h, len, p == GPU ? &gpuProp : &cpuProp, 0);
    cuMemMap(base + off, len, 0, h, 0);
    cuMemRelease(h);   // mapping keeps the memory alive; freed on cuMemUnmap
}

// GPU access for the whole range (missing access => undefined behaviour / fault on use).
CUmemAccessDesc devAcc = {0};
devAcc.location.type = CU_MEM_LOCATION_TYPE_DEVICE; devAcc.location.id = dev;
devAcc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
cuMemSetAccess(base, total_padded, &devAcc, 1);
// Optional CPU access: HOST_NUMA accessibility may only be set on HOST_NUMA allocations,
// so grant it per CPU run, never over the mixed range (the driver rejects that).
CUmemAccessDesc hostAcc = {0};
hostAcc.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;  // id is ignored for HOST_NUMA
hostAcc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
for (each CPU run [off, off+len)) cuMemSetAccess(base + off, len, &hostAcc, 1);

// teardown
cuMemUnmap(base, total_padded);
cuMemAddressFree(base, total_padded);
```

Notes:
- Requires CUDA 12.2 or later (`CU_MEM_LOCATION_TYPE_HOST_NUMA` and
  `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID` were added there; the attribute returns -1 on a system
  without NUMA). CUDA 12.9 adds `CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`
  to check support up front. CUDA 13.0 adds `CU_MEM_LOCATION_TYPE_HOST` (NUMA-agnostic host
  VMM). Verify against the installed `cuda.h`, and guard with `#if CUDA_VERSION >= ...`
  (these names are enumerators, not macros, so `#ifdef` does not work).
- To verify placement later, the handles are already released: use
  `cuMemRetainAllocationHandle(&h, base + off)`, then `cuMemGetAllocationPropertiesFromHandle`,
  then `cuMemRelease(h)`.
- If `cuMemCreate` with `HOST_NUMA` returns `CUDA_ERROR_NOT_SUPPORTED` or
  `CUDA_ERROR_INVALID_VALUE`, record it in the plan and fall back to `uvm`.
- `len` and `off` above must be multiples of `gran`. If an expert slab is not a multiple, this
  backend cannot place that tensor per expert. Pad the stride or group experts as in section 1,
  and log it, rather than silently rounding runs to 2 MiB.
- If the host-NUMA access descriptor is rejected, granting device access only is enough for GPU
  kernels. Load weights with `cuMemcpyHtoD` / `cudaMemcpy` (see section 6).
- The CUDA guide notes that EGM is mapped with 2 MiB pages, so very large ranges can see more
  GPU TLB misses. Benchmark before and after.
- Restrict GPUs with `CUDA_VISIBLE_DEVICES`, not cgroups. The CUDA guide says cgroups block EGM
  routing.
- Stream-ordered alternative: `cudaMemPoolCreate` with
  `props.location.type = cudaMemLocationTypeHostNuma`, then `cudaMallocAsync`. This gives a
  separate allocation, not a mixed single range, so prefer VMM for the single-tensor trick.

## 3. `numa`: mmap + mbind, GPU access via ATS

In the driver's NUMA mode (`NVreg_CoherentGPUMemoryMode=numa`, the default before driver R615 /
CUDA 13.4), GH200 exposes HBM as a CPU-less NUMA node, typically node 1 on a single GH200, with
Grace memory on node 0. From R615 on (and in GPU Operator deployments from driver 580.65.06) the
default is CDMM (Coherent Driver-based Memory Management): the GPU NUMA node exists but holds no
memory, `mbind`/`numactl` cannot place pages in HBM, and system-allocated pages are never
migrated to the GPU. Check with `grep -i coherent /proc/driver/nvidia/params` and
`numactl -H`. Under CDMM this backend can only place memory on the CPU side, so it cannot build
a mixed single range: use `egm` (with padding or grouping) or `uvm` instead, or ask the user
whether switching the driver to NUMA mode is acceptable (it needs a driver reload or reboot).

```c
#include <numaif.h>
#include <sys/mman.h>
#include <unistd.h>
#include <assert.h>

const size_t pg = (size_t)sysconf(_SC_PAGESIZE);          // 64 KiB on many Grace kernels; never hard-code
static size_t align_down(size_t x, size_t a) { return x / a * a; }
static size_t align_up  (size_t x, size_t a) { return (x + a - 1) / a * a; }

size_t total_mapped = align_up(total, pg);                 // mmap returns a page-aligned base
void *p = mmap(NULL, total_mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
madvise(p, total_mapped, MADV_NOHUGEPAGE);                 // before any mbind or touch: see "Transparent huge pages" below
unsigned long cpu_mask = 1UL << cpu_node, gpu_mask = 1UL << gpu_node;

// runs[0..n): maximal runs of same-placement experts, as byte ranges in the tensor:
//   runs[i].begin = first_expert * slab, runs[i].end = (last_expert + 1) * slab.
// Adjacent runs alternate GPU/CPU. Snap each interior boundary with the rule chosen in the design:
//   GPU_UP   : GPU runs grow outward  -> the straddling page goes to HBM (budget may be exceeded)
//   GPU_DOWN : GPU runs shrink inward -> the straddling page goes to CPU (budget is a hard bound)
size_t prev_end = 0;
for (int i = 0; i < n; i++) {
    size_t b = prev_end;                                   // start = previous snapped end (no gaps/overlap)
    size_t e;
    if (i == n - 1) {
        e = total_mapped;                                  // last run owns the tail of the last page
    } else {
        bool page_to_this_run = (runs[i].is_gpu == (rounding == GPU_UP));
        e = page_to_this_run ? align_up(runs[i].end, pg) : align_down(runs[i].end, pg);
        if (e < b) e = b;                                  // run shorter than a page collapsed
    }
    prev_end = e;
    runs[i].mapped_begin = b; runs[i].mapped_end = e;      // keep for the effective-placement log
    if (e == b) continue;                                  // nothing of its own: report under neighbour
    assert(b % pg == 0 && (e - b) % pg == 0);
    if (mbind((char*)p + b, e - b, MPOL_BIND, runs[i].is_gpu ? &gpu_mask : &cpu_mask,
              numa_max_node() + 2 /* maxnode: kernel uses maxnode-1 bits */,
              MPOL_MF_STRICT | MPOL_MF_MOVE) != 0)
        /* report errno and fail loudly */;
}
// then first-touch / load weights from the CPU so pages get faulted in under the policy
```

Why the alignment has to be explicit:

- `mbind(2)` returns `EINVAL` if `addr` is not page-aligned, and the kernel rounds `len` **up** to
  a page multiple without telling you. If you pass raw expert offsets, the first misaligned run
  start fails. If you round only the starts down, the straddling page gets the policy of
  whichever `mbind` call ran last. Either way the result is implicit and order-dependent.
- Snapping every boundary once, with one rule, makes the ranges contiguous, non-overlapping and
  page-aligned by construction. The `assert` documents that.
- The effective placement differs from the requested one by at most one page per GPU/CPU
  boundary. Log `Σ GPU bytes (effective) − Σ GPU bytes (requested)`, counted over the tensor
  bytes `[0, total)` and not the tail padding up to `total_mapped`. It is ≥ 0 for `GPU_UP` and
  ≤ 0 for `GPU_DOWN`. With a byte budget and `GPU_UP`, either subtract the worst case
  (`boundaries × pg`) from the budget beforehand or report the overshoot.
- If `slab % pg == 0` for a tensor, no boundary is misaligned and both rules give the same
  result. Still go through the same function, so there is only one code path.

- The GPU can dereference `p` directly when `cudaDevAttrPageableMemoryAccess == 1`.
  `cudaDevAttrPageableMemoryAccessUsesHostPageTables == 1` means ATS rather than HMM. Check
  both at startup.
- Alternative: `numa_alloc_onnode(size, node)` from libnuma gives one buffer per node. It is
  simple but cannot produce a single mixed range. That is acceptable only if the target keeps
  per-expert tensors.
- **Migration risk:** the NVIDIA driver may migrate system pages toward the GPU based on access
  counters, depending on driver version and module parameters. After a warm-up run, check
  `/proc/<pid>/numa_maps` or `move_pages(pid, n, pages, NULL, status, 0)` to confirm the
  placement held. If it did not, try `cudaMemAdvise` on the range, or use `egm`.
- Grace kernels often use 64 KiB base pages. Use `sysconf(_SC_PAGESIZE)` for alignment.

### Transparent huge pages

`mbind(MPOL_BIND, MPOL_MF_STRICT | MPOL_MF_MOVE)` sets the policy for future faults. Pages that
already exist keep their node, and on some kernels the call still returns 0, even with
`MPOL_MF_STRICT`. A huge page is the dangerous case.

With THP set to `always` (common on Grace; the PMD huge page is **512 MiB** on 64 KiB-page
kernels, 2 MiB on 4 KiB ones), the first touch anywhere in a huge-page-aligned block whose VMA
covers the whole block faults the entire block onto that VMA's node. If ranges are bound lazily,
for example one tensor at a time while earlier tensors are already being written, a touch near
the end of one tensor can fault a huge page that also covers the start of a tensor whose ranges
are not bound yet. The later `mbind` of that tensor's device ranges then leaves those pages on
the host node.

This happened in a llama.cpp implementation with one mapping for all expert tensors, where
writing a tensor's padding was the first touch. One 512 MiB huge page kept 23 of a tensor's 24
device ranges, 131 MiB, on the host node. The x86 test machine (2 MiB THP) migrated correctly in
the same situation, so this does not reproduce off the GH200.

Rules:
- Call `madvise(p, len, MADV_NOHUGEPAGE)` on the whole mapping right after `mmap`, before any
  `mbind` or touch. 512 MiB huge pages rarely fit inside a run of same-placement experts, so
  this costs nothing in practice.
- Bind **every** range of a mapping before any page of it is touched. One mapping per tensor,
  with all its ranges bound and then populated (`MADV_POPULATE_WRITE` or the weight copy), is
  the simplest way to get there.
- Before each `mbind`, `mincore` the range: resident pages mean something touched it too early.
  Warn with the count.
- Verify with `move_pages` over every placed range after load (SKILL.md, Phase 5, item 3).
  Per-node totals from `numa_maps` can hide this.

## 4. `uvm`: cudaMallocManaged + cudaMemAdvise

```c
void *p; cudaMallocManaged(&p, total, cudaMemAttachGlobal);
cudaMemLocation gpu = {.type = cudaMemLocationTypeDevice,   .id = dev};
cudaMemLocation cpu = {.type = cudaMemLocationTypeHostNuma, .id = numaId};  // or cudaMemLocationTypeHost
for (each run) {
    cudaMemAdvise(p + off, len, cudaMemAdviseSetPreferredLocation, p_is_gpu ? gpu : cpu);
    cudaMemAdvise(p + off, len, cudaMemAdviseSetAccessedBy, gpu);   // map remotely instead of faulting/migrating
}
// after loading weights:
cudaMemPrefetchAsync(p + off, len, p_is_gpu ? gpu : cpu, /*flags*/0, stream);
```

- Cast to `char *` for the offset arithmetic (`(char *)p + off`); `void *` arithmetic is not
  valid C++.
- The signatures of `cudaMemAdvise` and `cudaMemPrefetchAsync` taking `cudaMemLocation` are the
  `_v2` forms in CUDA 12.2–12.x and the default forms in CUDA 13. Match the installed headers.
- `SetAccessedBy` accepts only `Device` or `Host` locations, not `HostNuma`.
- Placement is only advisory. Verify it with `cudaMemRangeGetAttribute` using
  `cudaMemRangeAttributePreferredLocationType/Id` and `cudaMemRangeAttributeLastPrefetchLocationType/Id`
  (the plain `PreferredLocation` / `LastPrefetchLocation` attributes return a single int and
  cannot report a host NUMA node; both report what was requested, not residency). With CUDA
  13.4+, `cudaMemGetLocationInfo` reports actual residency. Also check HBM usage in
  `nvidia-smi` after warm-up.

## 5. Wrapping as a framework tensor

- **PyTorch:** write a small C++/CUDA extension that returns
  `torch::from_blob(ptr, sizes, strides, deleter, options.device(torch::kCUDA, dev))`. The
  deleter runs the backend's teardown. Avoid `CUDAPluggableAllocator`, because it replaces the
  allocator for *all* allocations. Note that `torch.cuda.memory_allocated()` will not count
  this memory, so measure with `nvidia-smi` or `cudaMemGetInfo` (egm/uvm), or the HBM NUMA node
  in `numastat -p <pid>` (numa).
  - For `nn.Parameter`, use `Parameter(tensor, requires_grad=False)` for inference.
  - Some PyTorch code paths call `cudaPointerGetAttributes`. For `numa`/`uvm` pointers, that
    reports host or managed memory, and a few checks may complain. Kernels such as Triton and
    CUTLASS work fine.
- **ggml / llama.cpp:** implement a backend buffer type, or patch the CUDA buffer allocation for
  `*_exps` tensors, so that the buffer's base pointer comes from the placed range.
- **Pure C++/CUDA projects:** replace the `cudaMalloc` of the expert weights.

## 6. Loading weights into the placed buffer

Allocate the placed buffer first, then load into it shard by shard. This keeps peak HBM equal to
the GPU budget.

- `egm` and `uvm`: `cudaMemcpy(H2D)` into the range always works. For `uvm` and `numa`, CPU
  stores also work.
- If the target repacks or permutes weights after loading, for example for Marlin or CUTLASS
  layouts, either run the repack first and then copy into the placed buffer, or point the repack
  output at the placed buffer. Never let it allocate a fresh full-size GPU tensor.

## 7. Pitfalls checklist

- [ ] A `.to("cuda")`, `.contiguous()`, `.clone()` or quantizer post-process ran after placement
      and quietly copied the tensor back to HBM.
- [ ] `egm` was forced onto a tensor whose slab is not a multiple of the 2 MiB granularity, and
      the runs were silently rounded to 2 MiB, so different experts than intended ended up on
      the GPU. Use `numa` for that tensor, or pad or group it and log the change.
- [ ] `mbind` was called with unaligned `addr`/`len`, or without an explicit rounding rule for
      boundary pages. Page size was hard-coded to 4 KiB on a 64 KiB-page kernel.
- [ ] `numa`: transparent huge pages left on, or ranges bound lazily after other parts of the
      mapping were already touched. A huge page faulted early keeps later device ranges on the
      host node, and `mbind` still returns 0 (section 3, "Transparent huge pages").
- [ ] Placement verified only through per-node totals (`numa_maps`, `numastat`, `nvidia-smi`),
      not page by page over every placed range.
- [ ] Companion per-expert tensors (scales, zeros, biases) were left out. Either place them the
      same way or keep them on the GPU if they are tiny.
- [ ] The router's expert ids no longer match after reordering experts. Remap them, or don't
      reorder.
- [ ] TP/EP: each rank must use its own GPU's nearest NUMA node and place only its local
      experts.
- [ ] CUDA graphs: capture after placement. Pointers are stable, so this is fine.
- [ ] Teardown leaks: allocate and free in a loop and watch memory.
- [ ] Performance: CPU-resident experts are bound by C2C bandwidth (several hundred GB/s versus
      several TB/s for HBM). Report the measured numbers, not assumptions.

## 8. Non-coherent fallback (PCIe systems)

Without ATS, the GPU cannot read pageable memory. Use `cudaHostAlloc(..., cudaHostAllocMapped)`
or `cudaHostRegister` on a buffer from `numa_alloc_onnode`, then call
`cudaHostGetDevicePointer`. This gives zero-copy over PCIe, which is far slower, and it is a
separate pointer rather than a single mixed range. Mention it only as a fallback. It is not the
GH200 path.
