#!/usr/bin/env bash
# Probe a machine for GH200 / Grace Hopper MoE-offload readiness.
# Read-only: prints information, changes nothing. Missing tools are reported, not fatal.
set -u

section() { printf '\n==== %s ====\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

section "Host"
uname -a
[ -r /etc/os-release ] && grep -E '^(PRETTY_NAME)=' /etc/os-release
echo "CPU arch: $(uname -m)"
have getconf && echo "Page size: $(getconf PAGESIZE) bytes"
[ -r /sys/kernel/mm/transparent_hugepage/enabled ] && echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"

section "GPU / driver"
if have nvidia-smi; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
  echo
  nvidia-smi -q | grep -iE 'Addressing Mode|CUDA (UMD )?Version|(Driver|KMD) Version|Product Name' | sort -u
else
  echo "nvidia-smi not found (not a GPU machine?)"
fi
echo
echo "CoherentGPUMemoryMode (numa = HBM onlined as a NUMA node; driver/CDMM = not):"
grep -i coherent /proc/driver/nvidia/params 2>/dev/null || echo "  (not reported)"
echo
echo "nvidia_uvm parameters (ATS mode, SAM migration, access counters; page migration depends on them):"
for p in uvm_ats_mode uvm_disable_sam_migration uvm_perf_access_counter_migration_enable; do
  f=/sys/module/nvidia_uvm/parameters/$p
  if [ -r "$f" ]; then echo "  $p=$(cat "$f")"; else echo "  $p: (not readable)"; fi
done
[ -r /proc/sys/kernel/numa_balancing ] && echo "numa_balancing=$(cat /proc/sys/kernel/numa_balancing)"
echo "Zones per node (an HBM node that is all Movable is normal in NUMA mode):"
grep -E '^Node [0-9]+, zone' /proc/zoneinfo 2>/dev/null | sort -u | head -n 20

section "CUDA toolkit"
if have nvcc; then nvcc --version | tail -n 2; else echo "nvcc not found"; fi
for h in /usr/local/cuda/include/cuda.h ${CUDA_HOME:+$CUDA_HOME/include/cuda.h}; do
  [ -r "$h" ] || continue
  echo "$h:"
  grep -m1 -E '#define CUDA_VERSION' "$h"
  grep -q CU_MEM_LOCATION_TYPE_HOST_NUMA "$h" && echo "  CU_MEM_LOCATION_TYPE_HOST_NUMA: present" \
    || echo "  CU_MEM_LOCATION_TYPE_HOST_NUMA: MISSING (egm backend unavailable with this toolkit)"
  grep -q CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID "$h" && echo "  CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID: present"
done

section "NUMA topology (look for a node holding GPU HBM, ~96-144 GB with no CPUs)"
if have numactl; then numactl -H; else
  echo "numactl not found; falling back to sysfs"
  for n in /sys/devices/system/node/node*; do
    [ -d "$n" ] || continue
    printf '%s cpus=%s ' "$(basename "$n")" "$(cat "$n/cpulist")"
    grep MemTotal "$n/meminfo" | awk '{print "MemTotal="$4$5}'
  done
fi

section "Python / PyTorch (optional)"
if have python3; then
  python3 - <<'EOF' 2>/dev/null || echo "torch not importable"
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  [{i}] {p.name} {p.total_memory/2**30:.1f} GiB cc={p.major}.{p.minor}")
EOF
  # Kernel packages whose version must match the target (e.g. vLLM MXFP4 needs a matching
  # triton_kernels; see references/frameworks.md).
  python3 - <<'EOF' 2>/dev/null || echo "triton not importable"
import triton
print("triton", triton.__version__)
try:
    import triton_kernels
    print("triton_kernels", triton_kernels.__file__)
except ImportError:
    print("triton_kernels: not installed in site-packages")
EOF
fi

section "Device attributes via CUDA runtime (optional, needs nvcc)"
if have nvcc; then
  tmp=$(mktemp -d)
  cat > "$tmp/q.cu" <<'EOF'
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
int main() {
  int n = 0; if (cudaGetDeviceCount(&n) != cudaSuccess) { puts("no CUDA devices"); return 0; }
  cuInit(0);
  for (int d = 0; d < n; ++d) {
    int pma = -1, pmaHost = -1, conc = -1;
    cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, d);
    cudaDeviceGetAttribute(&pmaHost, cudaDevAttrPageableMemoryAccessUsesHostPageTables, d);
    cudaDeviceGetAttribute(&conc, cudaDevAttrConcurrentManagedAccess, d);
    char numaStr[64];
    // CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID is an enumerator, not a macro, so #ifdef cannot detect it.
    // The shell wrapper greps the cuda.h this nvcc uses and defines HAVE_HOST_NUMA_ID if present.
#ifdef HAVE_HOST_NUMA_ID
    {
      int numa = -1; CUdevice cd;
      CUresult r = cuDeviceGet(&cd, d);
      if (r == CUDA_SUCCESS) r = cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd);
      if (r == CUDA_SUCCESS) snprintf(numaStr, sizeof numaStr, "%d", numa);
      else snprintf(numaStr, sizeof numaStr, "error(CUresult=%d)", (int)r);
    }
#else
    snprintf(numaStr, sizeof numaStr, "unavailable(cuda.h lacks CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID)");
#endif
    char vmmStr[64];
#if CUDA_VERSION >= 12090
    {
      int v = -1; CUdevice cd;
      CUresult r = cuDeviceGet(&cd, d);
      if (r == CUDA_SUCCESS) r = cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd);
      if (r == CUDA_SUCCESS) snprintf(vmmStr, sizeof vmmStr, "%d", v);
      else snprintf(vmmStr, sizeof vmmStr, "error(CUresult=%d)", (int)r);
    }
#else
    snprintf(vmmStr, sizeof vmmStr, "unavailable(CUDA < 12.9)");
#endif
    printf("dev %d: pageableMemoryAccess=%d usesHostPageTables(ATS)=%d concurrentManaged=%d hostNumaId=%s hostNumaVmmSupported=%s\n",
           d, pma, pmaHost, conc, numaStr, vmmStr);
  }
}
EOF
  # Detect the enumerator in the cuda.h that *this* nvcc compiles against.
  # Prefer nvcc's own include dir (resolving symlinks such as /usr/bin/nvcc), then common fallbacks.
  nvcc_bin="$(readlink -f "$(command -v nvcc)" 2>/dev/null || command -v nvcc)"
  defs=""
  for inc in "$(dirname "$(dirname "$nvcc_bin")")/include" ${CUDA_HOME:+"$CUDA_HOME/include"} /usr/local/cuda/include; do
    [ -r "$inc/cuda.h" ] || continue
    grep -q CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID "$inc/cuda.h" && defs="-DHAVE_HOST_NUMA_ID"
    break
  done
  if nvcc $defs -o "$tmp/q" "$tmp/q.cu" -lcuda >/dev/null 2>&1; then "$tmp/q"; else echo "compile failed (skipped)"; fi
  rm -rf "$tmp"
fi

section "Verdict hints"
echo "- GH200 expected: aarch64, 'Addressing Mode: ATS', pageableMemoryAccess=1, usesHostPageTables=1."
echo "- egm backend needs CU_MEM_LOCATION_TYPE_HOST_NUMA in cuda.h and a valid hostNumaId."
echo "- numa backend with GPU-side mbind needs CoherentGPUMemoryMode=numa and an HBM-sized CPU-less node;"
echo "  in CDMM (the default from driver R615 / CUDA 13.4) the GPU node shows 0 MB and mbind cannot place pages in HBM."
