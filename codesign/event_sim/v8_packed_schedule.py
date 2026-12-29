"""Bind ordered Tick band requests to the packed V8 publisher manifest."""
import argparse
from collections import Counter, defaultdict
import json
import sys
from pathlib import Path

SCHEMA = "tensor64-packed-v8-v1"
SECTOR = 512
TILES = {
    "v6c-q4-k-slab8-be-half-v1": 1184,
    "v6c-q6-k-slab8-be-half-v1": 1680,
    "v6r-q8-64x768-slab8-le-half-v1": 2176,
}
RAW = "gguf-native-le-v1"


def index_manifest(manifest):
    """Validate v1 extent geometry and return the authoritative band index."""
    if manifest["schema"] != SCHEMA or manifest["sector_bytes"] != SECTOR:
        raise ValueError("unsupported packed V8 manifest")
    bands = {}
    end = 0
    for extent in manifest["extents"]:
        name, expert = extent["name"], extent["expert"]
        start, rows, cols = extent["row_start"], extent["rows"], extent["cols"]
        band_id = f"{name}:{expert if expert is not None else '-'}:{start}"
        offset, payload = extent["offset"], extent["payload_offset"]
        valid, padded = extent["valid_bytes"], extent["padded_bytes"]
        if (extent["id"] != band_id or band_id in bands or start < 0
                or rows <= 0 or cols <= 0):
            raise ValueError(f"invalid packed band identity or shape: {band_id}")
        if (offset != end or offset % SECTOR or payload != offset or valid <= 0
                or padded != (valid + SECTOR - 1) // SECTOR * SECTOR):
            raise ValueError(f"invalid packed band backing: {band_id}")
        fmt = extent["format"]
        if fmt != RAW:
            tile = TILES.get(fmt)
            if (tile is None or start % 8 or rows % 8 or cols % 256
                    or rows // 8 * (cols // 256) * tile != valid):
                raise ValueError(f"invalid packed tile geometry: {band_id}")
            if tile == 2176 and (rows, cols) != (64, 768):
                raise ValueError(f"invalid V6R band shape: {band_id}")
        bands[band_id] = extent
        end = offset + padded
    if not bands or end != manifest["image_bytes"]:
        raise ValueError("packed image length does not match extents")
    return bands


def bind_requests(manifest, requests):
    """Return ordered requests bound to full extents, preserving repeated uses.

    Request metadata, such as dependency and lease IDs, stays on the request.
    Manifest bytes are image-relative. The transport assigns LBAs and live
    addresses after it has a file mapping and a grant.
    """
    bands = index_manifest(manifest)
    bound = []
    for request in requests:
        band_id = request["band_id"]
        if band_id not in bands:
            raise ValueError(f"unknown packed band: {band_id}")
        if "extent" in request:
            raise ValueError(f"request already has an extent: {band_id}")
        bound.append(dict(request, extent=dict(bands[band_id])))
    return bound


def embedding_tiles(extent, token_id):
    """Locate a tied embedding row using the same packed band as readout."""
    tile = TILES.get(extent["format"])
    row = token_id - extent["row_start"]
    if (extent["name"] != "token_embd.weight" or extent["expert"] is not None
            or tile not in (1184, 1680) or not 0 <= row < extent["rows"]):
        raise ValueError("expected a Q4 or Q6 tied band containing the token ID")
    tiles_per_slab = extent["rows"] // 8
    offsets = [
        extent["payload_offset"] + (slab * tiles_per_slab + row // 8) * tile
        for slab in range(extent["cols"] // 256)
    ]
    return dict(lane=row % 8, image_offsets=offsets, tile_bytes=tile)


def mark_decode_gate_preparation(requests):
    """Mark one optional PI-before-prepare edge per later position and layer.

    The runtime selects the first gate from live routes and may take the edge
    only after routing and with a readable source and a free landing. The
    saved request names the corresponding candidate in the comparison tape.
    """
    marked = set()
    for request in requests:
        if request["phase"] == "prefill" or request["stage"] != "gate":
            continue
        key = request["phase"], request["layer"]
        if key not in marked:
            request["prepare_after_pi_issue"] = {
                "kind": "q4_gate_input",
                "elements": 768,
                "requires": ["live_router_selection", "source_ready", "landing_available"],
            }
            marked.add(key)


def native_schedule(manifest, tape, routes, case, *, all_prompt_rows=False, decode_rank=4):
    """Bind the saved native work order, preserving phase and expert identity."""
    from .v8_native_hybrid import native_history

    prompt, predictions, history = native_history(tape, routes, case, decode_rank=decode_rank)
    bands = index_manifest(manifest)
    tensors = defaultdict(list)
    for extent in bands.values():
        tensors[extent["name"], extent["expert"]].append(extent)
    for extents in tensors.values():
        extents.sort(key=lambda e: e["row_start"])
        end = 0
        for e in extents:
            if e["row_start"] != end:
                raise ValueError(f"noncontiguous tensor rows: {e['id']}")
            end += e["rows"]

    tied = manifest["tied_embedding_head"]
    requests = []

    def project(phase, stage, name, *, layer=None, expert=None, jobs=1):
        extents = tensors[name, expert]
        if not extents:
            raise ValueError(f"missing packed tensor: {name}, expert {expert}")
        for e in extents:
            requests.append(dict(phase=phase, stage=stage, layer=layer, expert=expert,
                                 jobs=jobs, band_id=e["id"]))

    for step, groups in enumerate(history):
        phase = "prefill" if not step else f"decode{step}"
        inputs = prompt if not step else [predictions[step-1]]
        head = tensors[tied, None]
        for token in inputs:
            e = next((e for e in head if e["row_start"] <= token < e["row_start"]+e["rows"]), None)
            if e is None:
                raise ValueError(f"missing packed embedding row: {token}")
            tiles = embedding_tiles(e, token)
            requests.append(dict(phase=phase, stage="embedding", token=token,
                                 band_id=e["id"], gather=tiles))
        for layer in range(12):
            def weight(role):
                return f"blk.{layer}.{role}.weight"

            project(phase, "attention_norm", weight("attn_norm"), layer=layer)
            for stage, role in (("q", "attn_q"), ("k", "attn_k"),
                                ("v", "attn_v"), ("o", "attn_output")):
                jobs = 1 if not all_prompt_rows and layer == 11 and stage in ("q", "o") else len(inputs)
                project(phase, stage, weight(role), layer=layer, jobs=jobs)
            project(phase, "ffn_norm", weight("ffn_norm"), layer=layer)
            selected = groups[layer::12]
            if not all_prompt_rows and layer == 11:
                selected = selected[-1:]
            project(phase, "router", weight("ffn_gate_inp"), layer=layer, jobs=len(selected))
            for expert, jobs in sorted(Counter(e for ranks in selected for e in ranks).items()):
                for stage in ("gate", "up", "down"):
                    project(phase, stage, weight(f"ffn_{stage}_exps"),
                            layer=layer, expert=expert, jobs=jobs)
        project(phase, "output_norm", "output_norm.weight")
        project(phase, "head", tied)

    bound = bind_requests(manifest, requests)
    mark_decode_gate_preparation(bound)
    stages = defaultdict(Counter)
    for request in bound:
        stats = stages[request["phase"], request["stage"]]
        stats["requests"] += 1
        if "gather" in request:
            g = request["gather"]
            tile = g["tile_bytes"]
            stats["valid_bytes"] += tile * len(g["image_offsets"])
            stats["sector_bytes"] += SECTOR * len({
                sector for offset in g["image_offsets"]
                for sector in range(offset//SECTOR, (offset+tile-1)//SECTOR+1)
            })
        else:
            stats["valid_bytes"] += request["extent"]["valid_bytes"]
            stats["sector_bytes"] += request["extent"]["padded_bytes"]
    phases = defaultdict(dict)
    for (phase, stage), stats in stages.items():
        phases[phase][stage] = dict(stats)
    return dict(schema=SCHEMA, image_bytes=manifest["image_bytes"], case=case,
                prompt=prompt, predictions=predictions, native_routes=history,
                phases=dict(phases), requests=bound,
                **({"all_prompt_rows": True} if all_prompt_rows else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("requests", type=Path, help="Request JSON, or the native tape with --routes")
    parser.add_argument("--routes", type=Path, help="Bind the saved native tape and routes")
    parser.add_argument("--all-prompt-rows", action="store_true",
                        help="Keep the final-layer work for every prompt position")
    parser.add_argument("--case", default="b18")
    parser.add_argument("--decode-rank", type=int, default=4)
    args = parser.parse_args()
    manifest = json.load(sys.stdin) if str(args.manifest) == "-" else json.loads(args.manifest.read_text())
    requests = args.requests.read_text()
    result = (native_schedule(manifest, requests, args.routes.read_text(), args.case,
                              all_prompt_rows=args.all_prompt_rows, decode_rank=args.decode_rank)
              if args.routes else bind_requests(manifest, json.loads(requests)))
    print(json.dumps(result, separators=(",", ":") if args.routes else None,
                     indent=None if args.routes else 2))
