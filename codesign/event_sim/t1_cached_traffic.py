"""Count candidate packet traffic and logical KV traffic from cached T1 routes."""

import argparse
import json
from pathlib import Path


LAYERS = 12
KV_ELEMENTS_PER_ROLE = LAYERS * 4 * 64
KV_COMPUTE_ELEMENT_BYTES = 4


def kv_storage_width(trace):
    cache = trace["kv_cache"]
    if not trace["cached"] or cache["pruning"]:
        raise ValueError("expected an unpruned cached T1 trace")
    form = (cache["kind"], cache["key"], cache["value"])
    if form == ("DynamicCache", "torch.float32", "torch.float32"):
        return 4
    if form != ("HalfStorage", "torch.float16", "torch.float16"):
        raise ValueError("unsupported T1 cache storage")
    audit = cache.get("storage_audit", {})
    expected = sum(len(rows) for rows in trace["routes"].values())*KV_ELEMENTS_PER_ROLE
    for role in ("key", "value"):
        row = audit.get(role, {})
        if (row.get("returned"), row.get("written"), row.get("roundtrip_mismatch"),
                row.get("nonfinite")) != ("torch.float32", expected, 0, 0):
            raise ValueError(f"invalid FP16 storage audit for {role}")
    return 2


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


def declared_fanout(trace):
    """Read the exporter identity. Legacy T1 exports used four experts."""
    fanout = trace.get("adaptation", {}).get("fanout", 4)
    if type(fanout) is not int or fanout not in (2, 3, 4):
        raise ValueError("T1 fanout must be two, three or four")
    return fanout


def declared_layer_fanout(trace):
    """Return the adapter's route width for each layer in model order."""
    adaptation = trace.get("adaptation", {})
    mean = declared_fanout(trace)
    if "layer_fanout" not in adaptation:
        return (mean,) * LAYERS
    widths = adaptation["layer_fanout"]
    if (not isinstance(widths, (list, tuple)) or len(widths) != LAYERS
            or any(type(width) is not int or width not in (2, 3, 4) for width in widths)
            or sum(widths) != mean * LAYERS):
        raise ValueError("invalid T1 layer fanout or declared mean")
    return tuple(widths)


def replay(trace):
    layout = trace["candidate_layout"]
    if (layout["sector_bytes"], layout["embedding"]["tiles_per_row"]) != (512, 3):
        raise ValueError("unexpected sector or slab geometry")
    storage_width = kv_storage_width(trace)
    widths = declared_layer_fanout(trace)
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
            if any(len(layers) != LAYERS or any(
                len(rank) != width or len(set(rank)) != width
                or not all(type(e) is int and 0 <= e < 24 for e in rank)
                for rank, width in zip(layers, widths, strict=True)
            ) for layers in window):
                raise ValueError(f"{name} invalid T1 route")
            experts = len({(layer, e) for layers in window for layer, rank in enumerate(layers)
                           for e in rank})
            by_role = {role: {key: value * (LAYERS if role in layout["per_layer"] else
                                          experts if role in layout["per_expert"] else 1)
                              for key, value in sizes.items()}
                       for role, sizes in body.items()}
            # One grouped access per causal K/V vector, no replay per Q head.
            kv_elements = 2*KV_ELEMENTS_PER_ROLE
            grouped_elements = kv_elements*sum(range(start+1, end+1))
            phases.append({**decision, "expert_bundles": experts, "projection": by_role,
                           "embedding": embedding_bytes(inputs[start:end], layout),
                           "kv_write_bytes": kv_elements*(end-start)*storage_width,
                           "kv_grouped_read_bytes": grouped_elements*storage_width,
                           "kv_attention_fp32_read_bytes": grouped_elements*KV_COMPUTE_ELEMENT_BYTES,
                           "kv_live_payload_bytes": kv_elements*end*storage_width})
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
