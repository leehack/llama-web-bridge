#!/usr/bin/env python3
"""Summarises a native instrumented sd_spike stats JSON: op share of nodes and CPU time."""
import json
import sys
from collections import defaultdict

data = json.load(open(sys.argv[1]))
run = data["runs"][int(sys.argv[2]) if len(sys.argv) > 2 else -1]
ops = run["stats"]["ops"]
noop = {"NONE", "VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE"}
total_ms = sum(v["ms"] for phase in ops.values() for v in phase.values())
total_nodes = sum(v["count"] for phase in ops.values() for v in phase.values())
print(f"total_ms(run)={run['total_ms']:.1f} sum_op_ms={total_ms:.1f} nodes={total_nodes}")
print("marks", run["stats"]["marks_ms"])
for phase, entries in ops.items():
    agg = defaultdict(lambda: [0, 0.0, set()])
    for key, v in entries.items():
        name, *types = key.split("|")
        agg[name][0] += v["count"]
        agg[name][1] += v["ms"]
        agg[name][2].add("/".join(types))
    pms = sum(v[1] for v in agg.values())
    pn = sum(v[0] for v in agg.values())
    print(f"\n== {phase}: nodes={pn} ms={pms:.1f} ({100*pms/total_ms:.1f}% of op time)")
    for name, (n, ms, types) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print(f"  {name:22s} n={n:5d} ({100*n/pn:5.1f}%)  ms={ms:9.2f} ({100*ms/pms:5.1f}% phase, {100*ms/total_ms:5.1f}% total)  {sorted(types)}")
