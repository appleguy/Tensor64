"""Expand the deployed V8 model description for the existing C lookup generator."""
import json
from pathlib import Path

from generate_v8_lookup import FORMATS, ROLES

ROOT = Path(__file__).resolve().parent / "development/v6"


def manifest(description, layout):
    if description["image"] != layout["image"]:
        raise ValueError("raw and packed ranges refer to different images")
    sector = description["sector_bytes"]
    base = description["image_lba"]
    names = {code: name for name, code in ROLES.items()}
    formats = {code: name for name, code in FORMATS.items()}
    spans = []

    def add(name, offset, entry, row=0, expert=None):
        valid = entry["valid_bytes"]
        padded = (valid + sector - 1) // sector * sector
        if entry.get("padded_bytes", padded) != padded:
            raise ValueError(f"wrong sector padding for {name}")
        fmt = formats[entry["format"]] if "format" in entry else "gguf-native-le-v1"
        identity = f"{name}:{expert if expert is not None else '-'}:{row}"
        spans.append(dict(id=identity, name=name, expert=expert, row_start=row,
                          rows=entry["rows"], cols=entry["cols"], format=fmt,
                          offset=offset, payload_offset=offset, valid_bytes=valid, padded_bytes=padded))

    for name, entry in layout["raw"].items():
        for layer, start in enumerate(entry["sectors"]):
            tensor = name if name in ("output_norm.weight", "gguf_metadata") else f"blk.{layer}.{name}.weight"
            add(tensor, start * sector, entry)
    for packet in description["head"]:
        add("token_embd.weight", (packet["lba"] - base) * sector, packet, packet["row"])

    def matrix(layer, entry, experts):
        name = f"blk.{layer}.{names[entry['lookup_role']]}.weight"
        offset = (entry["first_lba"] - base) * sector
        for expert in experts:
            for index in range(entry["bands"]):
                add(name, offset, entry, index * entry["rows"], expert)
                offset += entry["padded_bytes"]

    for layer, group in enumerate(description["attention"]):
        for entry in group.values():
            matrix(layer, entry, (None,))
    for group in description["expert_layers"]:
        for entry in group["roles"].values():
            matrix(group["layer"], entry, range(description["experts"]))
    # The existing generator checks continuity through the final sector, exact
    # tensor shapes, padding, key uniqueness and completeness of both tables.
    return dict(schema="tensor64-packed-v8-v1", sector_bytes=sector,
                tied_embedding_head="token_embd.weight", image_bytes=layout["image_sectors"] * sector,
                extents=sorted(spans, key=lambda span: span["offset"]))


def deployed_manifest():
    data = manifest(json.loads((ROOT / "description_v8.json").read_text()),
                    json.loads((ROOT / "raw_layout.json").read_text()))
    return json.dumps(data, separators=(",", ":")).encode()


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
