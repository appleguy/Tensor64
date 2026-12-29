"""Export the fixed ordinary TBRF placement from physical TBJR prefill routes."""

import argparse
from collections import Counter
import json
from pathlib import Path

HALF_LAYERS = {0, 3, 6, 9, 10, 11}
SECTOR = 512
PACKED_BASE_LBA = 16136448
WINDOWS = ((0x100000, 0x800000), (0x1B40000, 0x2000000),
           (0x2020000, 0x2200000), (0x2E00000, 0x3800000))


def export(routes, reference, receipt):
    prefill = {(r["layer"], r["position"]): r["ids"]
               for r in routes["positions"] if r["phase"] == 1}
    expected = {(layer, pos) for layer in range(11) for pos in range(23)} | {(11, 22)}
    if set(prefill) != expected or any(len(set(ids)) != 4 for ids in prefill.values()):
        raise ValueError("expected physical TBJR shipping prefill routes")
    physical_pins = receipt["resident_expert"]["pin"]
    original = reference["placements"]
    slots = iter(row["slot"] for row in original)
    templates = {}
    for row in original:
        templates.setdefault(row["layer"], row)
    placed = []
    masks = []
    for layer, quota in enumerate(reference["quotas"]):
        fanout = Counter(expert for (l, _), ids in prefill.items() if l == layer for expert in ids)
        ranks = sorted(fanout, key=lambda expert: (-fanout[expert], expert))[:quota]
        masks.append(sum(1 << expert for expert in ranks))
        old = templates[layer]
        for expert in ranks:
            lo, hi = next(slots)
            start = lo + 2048
            guard = start + 784384
            if not any(wlo <= start - 4 < guard + 4 <= whi for wlo, whi in WINDOWS):
                raise ValueError("slot and guards outside requested range")
            bundle = f"v8.l{layer}.e{expert}"
            selected = f"prefill.l{layer}.pins_selected"
            fill_ids = []
            bands = []
            for band in old["bands"]:
                role = band["role"]
                rows_per_expert = 12 if role == "down" else 8
                sector = band["file_sector"] + (expert - old["expert"]) * rows_per_expert * band["sectors"]
                if band["lba"] - band["file_sector"] != PACKED_BASE_LBA:
                    raise ValueError("packed backing base changed")
                key = f"{bundle}.{role}.r{band['row']}"
                fill = f"{key}.fill"
                extent_end = start + band["pi_bytes"]
                if extent_end > guard or band["pi_bytes"] != band["sectors"] * SECTOR:
                    raise ValueError("invalid padded extent")
                bands.append({
                    "id": key, "role": role, "row": band["row"], "rows": 64,
                    "input_width": 512 if role == "down" else 768,
                    "format": "q6_half" if role == "down" and layer in HALF_LAYERS else "q4",
                    "file_sector": sector, "file_offset": sector * SECTOR,
                    "lba": PACKED_BASE_LBA + sector, "sd_sectors": band["sectors"],
                    "pi_bytes": band["pi_bytes"], "valid_bytes": band["valid_bytes"],
                    "cart_offset": start, "fill_event": fill,
                    "fill_after": [selected, *fill_ids[-1:]],
                    "prefill_pi_after": [fill],
                    "decode_pi_after": [f"{bundle}.ready"],
                })
                start = extent_end
                fill_ids.append(fill)
            placed.append({"layer": layer, "expert": expert, "fanout": fanout[expert],
                           "slot": [lo, hi], "guards": [lo + 2044, guard],
                           "ready_event": f"{bundle}.ready", "ready_after": fill_ids,
                           "release_event": "session.quiesced", "bands": bands})
    if masks != physical_pins or len(placed) != len(original):
        raise ValueError("selection does not match physical TBRF prefill pins")
    if sum(b["pi_bytes"] for slot in placed for b in slot["bands"]) != receipt["resident_expert"]["fill_bytes"]:
        raise ValueError("fill bytes do not match physical receipt")
    return {
        "schema": "tick-v8-tbrf-resident-control-v1",
        "case": "b18", "policy": "prefill_fanout_descending_expert_id_ascending",
        "packed_zhash": "bd8fae0b29570d3965a3b109dc3b1d9486c29f6ce03eecea3555b8edb510b32b",
        "cart_windows": WINDOWS, "cart_offsets_are_relative": True,
        "source_guest_grant_applies_to_sibling": False,
        "packed_rdram": {"observed_base": 0x802E7A00, "capacity": 65536,
                         "reuse_after": "prior_projection_last_use"},
        "miss_scratch": {"cart_offset": 0x2000200, "capacity": 65536},
        "placement": placed,
        "author": "tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("routes", "reference", "physical_score"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    score = json.loads(args.physical_score.read_text())
    result, = (entry["result"] for entry in score["captures"].values()
               if "phases" in entry["result"])
    print(json.dumps(export(json.loads(args.routes.read_text()),
                            json.loads(args.reference.read_text()), result["phases"][1]), indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
