"""Count candidate packet traffic and logical KV traffic from cached T1 routes."""

import argparse
import json
from pathlib import Path


def packet_bytes(groups):
    return {key: sum(entry["count"] * entry[key] for entry in groups)
            for key in ("valid_bytes", "padded_bytes")}


def embedding_bytes(tokens, layout):
    tile = layout["embedding"]["tile_bytes"]
    sectors = 0
    for token in tokens:
        band = next(b for b in layout["head"]
                    if b["row_start"] <= token < b["row_start"] + b["count"]*b["rows"])
        row = (token - band["row_start"]) % band["rows"]
        offsets = [(slab * (band["rows"] // 8) + row // 8)*tile for slab in range(3)]
        sectors += len({sector for off in offsets
                        for sector in range(off//512, (off+tile-1)//512 + 1)})
    return {"valid_bytes": len(tokens)*3*tile, "padded_bytes": sectors*512}


def replay(trace):
    layout = trace["candidate_layout"]
    if (layout["sector_bytes"], layout["embedding"]["tiles_per_row"]) != (512, 3):
        raise ValueError("unexpected sector or slab geometry")
    cache = trace["kv_cache"]
    if (not trace["cached"] or cache["pruning"]
            or (cache["key"], cache["value"]) != ("torch.float32", "torch.float32")):
        raise ValueError("expected unpruned cached FP32 T1 trace")
    body = {role: packet_bytes(groups)
            for scope in ("per_layer", "per_expert") for role, groups in layout[scope].items()}
    body["head"] = packet_bytes(layout["head"])
    cases = {}
    for record in trace["records"]:
        name = record["id"]
        rows = trace["routes"][name]
        prompt = record["prompt_ids"]
        outputs = record["ids"]
        inputs = [*prompt, *outputs[:-1]]
        decisions = trace["decisions"][name]
        if len(decisions) != len(outputs) or len(rows) != len(inputs):
            raise ValueError(f"{name} route and token length mismatch")
        phases = []
        start = 0
        for position, (decision, output) in enumerate(zip(decisions, outputs, strict=True),
                                                       start=len(prompt)-1):
            end = position + 1
            if decision != dict(position=position, input_id=inputs[position], output_id=output,
                                kv_before=start, kv_after=end):
                raise ValueError(f"{name} token or cache continuity mismatch")
            window = rows[start:end]
            if any(len(layers) != 12 or any(
                len(rank) != 4 or len(set(rank)) != 4 or not all(0 <= e < 24 for e in rank)
                for rank in layers
            ) for layers in window):
                raise ValueError(f"{name} invalid T1 route")
            experts = len({(layer, e) for layers in window for layer, rank in enumerate(layers)
                           for e in rank})
            by_role = {role: {key: value * (12 if role in layout["per_layer"] else
                                          experts if role in layout["per_expert"] else 1)
                              for key, value in sizes.items()}
                       for role, sizes in body.items()}
            # One grouped access per causal K/V vector, no replay per Q head.
            kv_per_position = 12 * 2 * 4 * 64 * 4
            phases.append({**decision, "expert_bundles": experts, "projection": by_role,
                           "embedding": embedding_bytes(inputs[start:end], layout),
                           "kv_write_bytes": kv_per_position*(end-start),
                           "kv_grouped_read_bytes": kv_per_position*sum(range(start+1, end+1))})
            start = end
        cases[name] = {"terminal": record["end"], "phases": phases}
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(path): replay(json.loads(path.read_text())) for path in args.traces},
                     indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
