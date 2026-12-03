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
  nvidia-smi -q | grep -iE 'Addressing Mode|CUDA Version|Product Name' | sort -u
else
  echo "nvidia-smi not found (not a GPU machine?)"
fi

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
    int pma = -1, pmaHost = -1, conc = -1, numa = -1;
    cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, d);
    cudaDeviceGetAttribute(&pmaHost, cudaDevAttrPageableMemoryAccessUsesHostPageTables, d);
    cudaDeviceGetAttribute(&conc, cudaDevAttrConcurrentManagedAccess, d);
#ifdef CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID
    CUdevice cd; cuDeviceGet(&cd, d); cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd);
#endif
    printf("dev %d: pageableMemoryAccess=%d usesHostPageTables(ATS)=%d concurrentManaged=%d hostNumaId=%d\n",
           d, pma, pmaHost, conc, numa);
  }
}
EOF
  if nvcc -o "$tmp/q" "$tmp/q.cu" -lcuda >/dev/null 2>&1; then "$tmp/q"; else echo "compile failed (skipped)"; fi
  rm -rf "$tmp"
fi

section "Verdict hints"
echo "- GH200 expected: aarch64, 'Addressing Mode: ATS', pageableMemoryAccess=1, usesHostPageTables=1."
echo "- egm backend needs CU_MEM_LOCATION_TYPE_HOST_NUMA in cuda.h and a valid hostNumaId."
echo "- numa backend with GPU-side mbind needs HBM visible as a CPU-less NUMA node."
