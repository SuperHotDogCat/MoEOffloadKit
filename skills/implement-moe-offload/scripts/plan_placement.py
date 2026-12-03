#!/usr/bin/env python3
"""Reference implementation of count-based MoE expert placement (which experts stay in GPU HBM).

The modified target software implements this same selection internally, driven by its own
--moe-offload-* options. This script is the oracle: port/vendor it, and compare the target's
logged placement against its output in tests.

Input: routing-count statistics as JSON   {layer_id: {expert_id: count}}
       (keys may be ints or strings; experts missing from a layer count as 0).
Output: expected placement JSON:

{
  "version": 1,
  "policy": "global" | "per-layer",
  "num_experts": E,
  "layers": {
    "<layer_id>": {"gpu": [sorted expert ids], "cpu": [sorted expert ids],
                   "gpu_hit_rate": fraction of this layer's routed tokens served from HBM}
  },
  "summary": {...}
}

Budget (choose one):
  --gpu-experts N           total number of (layer, expert) pairs kept on GPU
  --gpu-experts-per-layer K same K for every layer (implies --policy per-layer)
  --gpu-budget-gib X        HBM budget for experts; needs --expert-bytes

Policies:
  global     greedy over all (layer, expert) pairs by count -> maximizes the total
             fraction of expert accesses served from HBM. Layers may get different k.
  per-layer  same number of GPU experts in every layer, top-k by count inside each layer.

Only the standard library is used, so this runs on a login node or laptop.
"""
import argparse
import json
import math
import sys


def load_counts(path):
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        sys.exit("counts file must be a JSON object {layer_id: {expert_id: count}}")
    counts = {}
    for lk, experts in raw.items():
        if not isinstance(experts, dict):
            sys.exit(f"layer {lk!r}: expected an object {{expert_id: count}}")
        layer = int(lk)
        counts[layer] = {}
        for ek, c in experts.items():
            if c is None or float(c) < 0:
                sys.exit(f"layer {lk}, expert {ek}: count must be a non-negative number")
            counts[layer][int(ek)] = float(c)
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("counts", help="JSON {layer_id: {expert_id: count}}")
    ap.add_argument("-o", "--output", default="placement.json")
    ap.add_argument("--num-experts", type=int,
                    help="experts per layer (E). Default: max expert id seen + 1. "
                         "Set it explicitly if some experts were never routed.")
    ap.add_argument("--policy", choices=["global", "per-layer"], default="global")
    b = ap.add_mutually_exclusive_group(required=True)
    b.add_argument("--gpu-experts", type=int)
    b.add_argument("--gpu-experts-per-layer", type=int)
    b.add_argument("--gpu-budget-gib", type=float)
    ap.add_argument("--expert-bytes", type=int,
                    help="bytes of ONE expert in ONE layer, summed over all its per-expert tensors "
                         "(e.g. w13 + w2 + scales). Required with --gpu-budget-gib; also used for reporting.")
    ap.add_argument("--granularity", type=int, default=2 * 1024 * 1024,
                    help="mapping granularity in bytes for the alignment warning (default 2 MiB)")
    args = ap.parse_args()

    counts = load_counts(args.counts)
    if not counts:
        sys.exit("counts file has no layers")
    max_seen = max((e for d in counts.values() for e in d), default=-1)
    E = args.num_experts if args.num_experts else max_seen + 1
    if max_seen >= E:
        sys.exit(f"expert id {max_seen} >= --num-experts {E}")
    layers = sorted(counts)
    L = len(layers)
    total_pairs = L * E

    # Resolve the budget to a number of (layer, expert) pairs.
    policy = args.policy
    if args.gpu_experts_per_layer is not None:
        policy = "per-layer"
        n_gpu = args.gpu_experts_per_layer * L
    elif args.gpu_experts is not None:
        n_gpu = args.gpu_experts
    else:
        if not args.expert_bytes:
            sys.exit("--gpu-budget-gib requires --expert-bytes")
        n_gpu = int(args.gpu_budget_gib * 2**30 // args.expert_bytes)
    n_gpu = max(0, min(n_gpu, total_pairs))

    # Deterministic tie-break: higher count first, then lower layer id, then lower expert id.
    gpu = {l: set() for l in layers}
    if policy == "global":
        pairs = sorted(((counts[l].get(e, 0.0), l, e) for l in layers for e in range(E)),
                       key=lambda t: (-t[0], t[1], t[2]))
        for _, l, e in pairs[:n_gpu]:
            gpu[l].add(e)
    else:
        k = n_gpu // L
        if n_gpu % L:
            print(f"note: per-layer policy uses k={k} per layer ({k * L} experts), "
                  f"{n_gpu % L} budget slot(s) unused", file=sys.stderr)
        for l in layers:
            ranked = sorted(range(E), key=lambda e: (-counts[l].get(e, 0.0), e))
            gpu[l] = set(ranked[:k])

    out_layers, tot_hits, tot_all = {}, 0.0, 0.0
    for l in layers:
        layer_total = sum(counts[l].values())
        hits = sum(counts[l].get(e, 0.0) for e in gpu[l])
        tot_hits += hits
        tot_all += layer_total
        out_layers[str(l)] = {
            "gpu": sorted(gpu[l]),
            "cpu": sorted(set(range(E)) - gpu[l]),
            "gpu_hit_rate": round(hits / layer_total, 6) if layer_total else None,
        }

    n_used = sum(len(g) for g in gpu.values())
    summary = {
        "num_layers": L,
        "gpu_experts": n_used,
        "cpu_experts": total_pairs - n_used,
        "gpu_fraction_of_experts": round(n_used / total_pairs, 6),
        "weighted_gpu_hit_rate": round(tot_hits / tot_all, 6) if tot_all else None,
        "min_gpu_experts_in_a_layer": min(len(g) for g in gpu.values()),
        "max_gpu_experts_in_a_layer": max(len(g) for g in gpu.values()),
    }
    if args.expert_bytes:
        summary["expert_bytes"] = args.expert_bytes
        summary["gpu_gib"] = round(n_used * args.expert_bytes / 2**30, 3)
        summary["cpu_gib"] = round((total_pairs - n_used) * args.expert_bytes / 2**30, 3)
        if args.expert_bytes % args.granularity:
            summary["warning"] = (
                f"expert_bytes ({args.expert_bytes}) is not a multiple of granularity ({args.granularity}); "
                "per-tensor slab sizes must be checked — see references/backends.md section 1")

    result = {"version": 1, "policy": policy, "num_experts": E,
              "source_counts": args.counts, "layers": out_layers, "summary": summary}
    with open(args.output, "w") as f:
        json.dump(result, f, indent=1)
    json.dump(summary, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
