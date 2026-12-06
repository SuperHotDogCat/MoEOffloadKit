# Integration archetypes: how the target already treats CPU memory

Almost every LLM serving or inference system falls into one of three archetypes,
depending on whether it can already put weights in CPU memory and, if so, where
those weights are computed. The archetype is the first hint for *where* the
GH200 offload plugs in and *how much* new surface it needs.

It is a hint, not a decision. Classify the target in Phase 2, then confirm the
integration path against the whole repository: how loading, quantization,
parallelism, CUDA graphs and the existing options actually work. A target can
mix archetypes (one path per backend or per quantization method). Record the
archetype, the evidence (`path:line`) and the chosen path in
`MOE_OFFLOAD_PLAN.md`.

## How to classify

Search for the existing CPU offload feature (flags such as `--cpu-offload-gb`,
`--override-tensor`, `device_map`, `offload_folder`, `--n-cpu-moe`, pinned or
host buffers, `cudaHostAlloc` / `cudaMallocHost` / `pin_memory()`, UVA). Then
answer two questions:

1. Can the target already keep (some) weights in CPU memory?
2. If so, which device runs the computation on those weights?

| Archetype | Existing CPU offload | Computed on | Typical example |
|---|---|---|---|
| A | Yes | GPU (pinned / UVA host memory read by GPU kernels) | vLLM `--offload-backend uva` / `--cpu-offload-gb` |
| B | Yes | CPU (the CPU backend computes the offloaded ops) | llama.cpp `-ot exps=CPU`, `--n-cpu-moe` (decode); KTransformers |
| C | No | Always GPU | Many research or single-purpose engines |

A common variant sits between A and C: the existing offload keeps weights in host memory but
**copies them to the GPU** before each use (SGLang `--cpu-offload-gb`, vLLM's `prefetch`
offload backend, accelerate's `device_map` offload). The GPU computes, but never on host memory
in place. Reuse its options and plumbing as in A, but treat the memory path as new, as in C.
Likewise, llama.cpp is B for decode, but with op offload (on by default) large batches upload
host weights and run on CUDA, so check both batch regimes. See `frameworks.md` for details.

## Archetype A: offload exists, and the GPU already computes on host memory

The target already has the hard parts: a path that allocates weights outside
HBM, hands GPU kernels a pointer into host memory, and keeps execution on the
GPU. The GH200 offload is mostly **a different memory source** for the same
path.

- Replace how the offloaded tensor's memory is obtained (pinned host buffer →
  mixed-placement tensor from the egm / numa / uvm helper), and keep the rest
  of the plumbing.
- Reuse the existing option and its config plumbing where its meaning fits:
  for example, make the existing feature select experts by routing counts
  when a count file is given, instead of adding a parallel option family.
  Add new options only for what the existing one cannot express (the count
  file, the policy, the backend).
- Check how the existing feature decides *what* to offload (by bytes, by
  layer, by module) and whether that selection must be replaced by the
  count-based placement or can coexist with it. Both together must not offload
  the same tensor twice.

## Archetype B: offload exists, but offloaded weights are computed on the CPU

Here the existing feature moves both storage *and* computation. The GH200 goal
keeps computation on the GPU and moves only storage, so the memory change is
the same as in A, but the execution placement must also change.

- First check how easy it is to change the execution device for the offloaded
  tensors: does the scheduler choose the backend from the buffer type, from an
  explicit assignment, or from a per-op support check? Can a GPU backend accept
  a host-resident (ATS-accessible) buffer?
- **If changing the execution device is easy** (one decision point that the
  offload path already passes through): hook the existing offload path. When
  GH200 offload is active, allocate the offloaded tensors with the placement
  helper and keep them assigned to the GPU backend. Users then keep using the
  option they already know.
- **If it is not easy** (execution placement is spread across the scheduler,
  graph splitting or backend selection): add a new option that enables the
  GPU-computed offload path, and leave the existing CPU-computed offload
  untouched. Do not entangle the two.
- Either way, the existing CPU-computed offload must keep working, and the two
  must have a clear rule when both are requested (one wins with a log line, or
  a startup error naming both options).

## Archetype C: no CPU offload at all

The target assumes every weight lives in HBM and runs on the GPU. That is
usually the easiest case: kernels already run on the GPU, so on GH200 it is
enough to **replace the memory behind the MoE expert tensors** at allocation
time with a mixed-placement tensor. No execution placement changes are needed.

- Find the single allocation point for expert weights and hook it there.
- Check that nothing assumes the caching allocator owns the memory (memory
  accounting, `torch.cuda.memory_allocated` based KV-cache sizing, IPC handle
  export, defragmentation). Such code may need to account for, or skip, the
  externally allocated tensor.
- New options are needed, because there is no existing feature to extend. Keep
  them few and follow the target's option conventions.

## What does not change between archetypes

The ground rules (`ground-rules.md`) apply to every archetype: allocate
during model load, check quantization methods that reallocate weights, keep
default-on features working, make leaks and errors easy to detect, prefer
existing options and mechanisms, and support multiple GPUs where feasible.
