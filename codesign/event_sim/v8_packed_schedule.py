"""Bind ordered Tick band requests to the packed V8 publisher manifest."""
import argparse
import json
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
            or tile != 1680 or not 0 <= row < extent["rows"]):
        raise ValueError("expected a Q6 tied band containing the token ID")
    tiles_per_slab = extent["rows"] // 8
    offsets = [
        extent["payload_offset"] + (slab * tiles_per_slab + row // 8) * tile
        for slab in range(extent["cols"] // 256)
    ]
    return dict(lane=row % 8, image_offsets=offsets, tile_bytes=tile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("requests", type=Path, help="JSON array of requests with band_id")
    args = parser.parse_args()
    print(json.dumps(bind_requests(json.loads(args.manifest.read_text()),
                                   json.loads(args.requests.read_text())), indent=2))
