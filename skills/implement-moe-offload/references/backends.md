# Backends for mixed-placement expert tensors on GH200

Each backend produces **one contiguous virtual range** that holds an `(E, ...)` expert tensor in
which each expert slab is backed by either GPU HBM or Grace CPU memory. The GPU kernel gets a
single pointer.

The snippets below are templates. They are written from the CUDA Programming Guide and Linux man
pages and have **not** been compiled here. Check the signatures against the installed headers,
because several CUDA memory APIs changed signature in CUDA 13. Check every return code.

## Contents
1. Common layout math
2. `egm`: CUDA VMM with `CU_MEM_LOCATION_TYPE_HOST_NUMA`
3. `numa`: mmap + mbind over ATS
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
    boundary is usually acceptable. One expert may then straddle two placements.
- Placement is easiest when the GPU-resident experts are a prefix `[0, k)`. That needs only two
  mappings. Arbitrary sets work too, as one mapping per run of consecutive experts with the
  same placement.

## 2. `egm`: CUDA VMM with host-NUMA physical memory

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
cuMemGetAllocationGranularity(&g1, &gpuProp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
cuMemGetAllocationGranularity(&g2, &cpuProp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
size_t gran = max(g1, g2);                         // chunk sizes/offsets must be multiples

CUdeviceptr base;
cuMemAddressReserve(&base, total_padded, gran, 0, 0);

for (each run [off, off+len) with placement p) {
    CUmemGenericAllocationHandle h;
    cuMemCreate(&h, len, p == GPU ? &gpuProp : &cpuProp, 0);
    cuMemMap(base + off, len, 0, h, 0);
    cuMemRelease(h);   // mapping keeps the memory alive; freed on cuMemUnmap
}

CUmemAccessDesc acc[2] = {0};
acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;    acc[0].location.id = dev;
acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; acc[1].location.id = numaId;  // optional: CPU access
acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
cuMemSetAccess(base, total_padded, acc, 1 /* or 2 */);  // missing access => fault on use

// teardown
cuMemUnmap(base, total_padded);
cuMemAddressFree(base, total_padded);
```

Notes:
- Requires a CUDA version that has `CU_MEM_LOCATION_TYPE_HOST_NUMA`, which was added in the
  CUDA 12.x series. Verify it against the installed `cuda.h`.
- If `cuMemCreate` with `HOST_NUMA` returns `CUDA_ERROR_NOT_SUPPORTED` or
  `CUDA_ERROR_INVALID_VALUE`, record it in the plan and fall back to the `numa` backend.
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

GH200 in its default mode exposes HBM to Linux as a NUMA node, typically node 1 on a single
GH200, with the Grace CPU memory on node 0. Confirm this with `numactl -H`. Some driver modes,
such as CDMM, hide HBM from the OS. If HBM is not a NUMA node, this backend can only place
memory on the CPU side, so combine it with a normal `cudaMalloc` for the GPU part or use `egm`.

```c
#include <numaif.h>
#include <sys/mman.h>

void *p = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
unsigned long cpu_mask = 1UL << cpu_node, gpu_mask = 1UL << gpu_node;
// for each run (offsets page-aligned):
mbind((char*)p + off, len, MPOL_BIND, p_is_gpu ? &gpu_mask : &cpu_mask,
      sizeof(unsigned long) * 8, MPOL_MF_STRICT | MPOL_MF_MOVE);
// then first-touch / load weights from the CPU so pages get faulted in under the policy
```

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

- The signatures of `cudaMemAdvise` and `cudaMemPrefetchAsync` taking `cudaMemLocation` are the
  `_v2` forms in CUDA 12.x and the default forms in CUDA 13. Match the installed headers.
- Placement is only advisory. Verify it with
  `cudaMemRangeGetAttribute(..., cudaMemRangeAttributePreferredLocation / LastPrefetchLocation, ...)`
  and with the HBM usage reported by `nvidia-smi` after warm-up.

## 5. Wrapping as a framework tensor

- **PyTorch:** write a small C++/CUDA extension that returns
  `torch::from_blob(ptr, sizes, strides, deleter, options.device(torch::kCUDA, dev))`. The
  deleter runs the backend's teardown. Avoid `CUDAPluggableAllocator`, because it replaces the
  allocator for *all* allocations. Note that `torch.cuda.memory_allocated()` will not count
  this memory, so measure with `nvidia-smi` or `cudaMemGetInfo`.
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
