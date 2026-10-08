#!/usr/bin/env python3
"""Prints per-phase timings, heap and scheduler stats from run_browser.mjs / sd_spike result JSON files."""
import json
import sys

for path in sys.argv[1:]:
    d = json.load(open(path))
    name = path.split("/")[-1][:-5]
    if not d.get("ok", True):
        print(f"{name}: FAILED {str(d.get('error'))[:200]}")
        continue
    t = d.get("timings", {})
    head = f"{name}: load={t.get('load_ms', d.get('load_ms', 0)):.0f}ms"
    if "heap_final_bytes" in d:
        head += f" heap_after_load={d['heap_after_load_bytes']/2**20:.0f}MiB heap_final={d['heap_final_bytes']/2**20:.0f}MiB wasm={d['wasm_bytes']/2**20:.1f}MiB gpu_rss={d['peak_gpu_process_rss_kb']/1024:.0f}MiB fetch={t.get('model_fetch_ms',0):.0f}ms write={t.get('model_write_ms',0):.0f}ms module={t.get('module_ms',0):.0f}ms"
    print(head)
    for i, run in enumerate(d["runs"]):
        m = run["stats"]["marks_ms"]
        te = m.get("text_encode_done", 0)
        un = m.get("unet_done", 0) - te
        va = m.get("vae_decode_done", 0) - m.get("unet_done", 0)
        line = f"  run{i}: total={run['total_ms']:7.1f}  text={te:7.1f} unet={un:7.1f} vae={va:7.1f}"
        sched = run["stats"].get("sched")
        if sched and sched.get("enabled"):
            parts = []
            for backend, st in sched["backends"].items():
                parts.append(f"{backend}: splits={st['splits']} nodes={st['nodes']} compute={st['compute_ms']:.1f}ms")
            copies = "; ".join(f"{k}: n={v['count']} {v['bytes']/2**20:.1f}MiB {v['ms']:.1f}ms" for k, v in sched["copies"].items())
            line += "\n      " + " | ".join(parts) + "\n      copies: " + copies
            if i == len(d["runs"]) - 1:
                for backend, st in sched["backends"].items():
                    print(f"      ops[{backend}]: {st['ops']}")
        print(line)
