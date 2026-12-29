"""Replay grouped-KV host traces against one immutable V8 cart placement."""

import argparse
import json
from pathlib import Path


def geometry(roles):
    return {
        "calls": sum(row.get("bands", 1) for row in roles),
        "issued_bytes": sum(row.get("bands", 1) * row["padded_bytes"] for row in roles),
        "valid_bytes": sum(row.get("bands", 1) * row["valid_bytes"] for row in roles),
    }


def replay(trace, model, placement):
    if trace["packed_zhash"] != model["image"] or model["image"] != placement["packed_zhash"]:
        raise ValueError("trace, geometry and placement must name the same packed image")
    if not trace["TB_LAST_ONLY"] or trace["TB_ROUTE"] or trace["fanout"] != model["top_k"]:
        raise ValueError("expected natural routes with shipping prompt pruning")
    pinned = {(row["layer"], row["expert"]) for row in placement["placement"]}
    expert = {row["layer"]: geometry(list(row["roles"].values()))
              for row in model["expert_layers"]}
    attention = geometry([band for layer in model["attention"] for band in layer.values()])
    head = geometry(model["head"])
    cases = {}
    for name, case in trace["cases"].items():
        phases = []
        ready = set()
        for phase in case["phases"]:
            reads = phase["reads"]
            groups = {(row["layer"], expert_id)
                      for row in phase["routes"] for expert_id in row["experts"]}
            demand = {key: sum(expert[layer][key] for layer, _ in groups)
                      for key in ("calls", "issued_bytes", "valid_bytes")}
            sd_hits = {key: 0 for key in demand}
            pi = demand.copy()
            hits = groups & ready
            for key in demand:
                sd_hits[key] = sum(expert[layer][key] for layer, _ in hits)
            if phase["phase"] == "prefill":
                ready = groups & pinned
            for name_in_trace, dense in (("attn", attention), ("head", head)):
                if name_in_trace in reads:
                    host = reads[name_in_trace]
                    if (host["sector_requests"], host["sector_bytes"]) != (dense["calls"], dense["issued_bytes"]):
                        raise ValueError("dense media does not match packed geometry")
                    for key, value in dense.items():
                        pi[key] += value
                        if phase["phase"] == "decode":
                            sd_hits[key] += value
            if (demand["issued_bytes"], demand["calls"]) != (
                sum(reads.get(role, {}).get("sector_bytes", 0) for role in ("gate", "down")),
                sum(reads.get(role, {}).get("sector_requests", 0) for role in ("gate", "down")),
            ):
                raise ValueError("expert media does not match packed geometry")
            for role in reads.keys() - {"gate", "down", "attn", "head"}:
                host = reads[role]
                pi["calls"] += host["sector_requests"]
                pi["issued_bytes"] += host["sector_bytes"]
                pi["valid_bytes"] += host["bytes"]
            phases.append({
                **{key: phase[key] for key in ("phase", "decision", "input_ids", "output_id", "stop",
                                               "kv_write_B", "kv_read_B") if key in phase},
                "expert_hits": len(hits), "expert_misses": len(groups - hits),
                "resident_experts": sorted(ready), "route_groups": sorted(groups),
                "pi": pi, "sd": {key: value - sd_hits[key] for key, value in pi.items()},
            })
        cases[name] = {**case, "phases": phases}
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kv16_trace", "kv8_trace", "model", "placement"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    model, placement = (json.loads(p.read_text()) for p in (args.model, args.placement))
    result = {arm: replay(json.loads(path.read_text()), model, placement)
              for arm, path in (("kv16", args.kv16_trace), ("kv8", args.kv8_trace))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
