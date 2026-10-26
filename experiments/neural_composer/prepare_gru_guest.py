"""Create private held-out one-step vectors and the Ares guest C table."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from . import dataset, neural_events
from .cohort import _first, _windows
from .fixedpoint import FixedPointModel, PRIVATE_ROOT


def _c_rows(values, indent=4):
    prefix = " " * indent
    return ",\n".join(prefix + "{ " + ", ".join(str(v) for v in row) + " }"
                       for row in values)


def _c_hidden(values):
    parts = []
    for case in values:
        layers = []
        for layer in case:
            layers.append("        {" + ", ".join(str(v) for v in layer) + "}")
        parts.append("    {\n" + ",\n".join(layers) + "\n    }")
    return ",\n".join(parts)


def build_vectors(model_export: Path, manifest: Path, output_dir: Path,
                  *, count: int = 8, seed: int = 20261025) -> dict:
    output_dir = Path(output_dir).resolve()
    if PRIVATE_ROOT not in output_dir.parents:
        raise ValueError("music-derived guest vectors must stay under /Volumes/NVM/Tensor64-Private")
    if not 1 <= count <= 8:
        raise ValueError("one to eight guest vectors fit the Ares SRAM receipt")
    model_data = Path(model_export).read_bytes()
    fp = FixedPointModel(model_data)
    _, metadata = dataset.open_manifest(manifest)
    if metadata.get("rights_status") != "research-only-unverified":
        raise ValueError("expected the private research-only dataset manifest")
    validation = _first(manifest, "valid", 16, 49)
    windows = list(_windows(validation, 48, seed + 1, count=count))
    rng = random.Random(seed)
    vectors = []
    for index, (_, rows) in enumerate(windows):
        timestep = rng.randrange(48)
        runs = neural_events.run_features(rows[:-1])[timestep]
        if index == 0:
            initial_hidden = [[0] * 64 for _ in range(2)]
        elif index == 1:
            initial_hidden = [[127] * 64 for _ in range(2)]
        elif index == 2:
            initial_hidden = [[-128] * 64 for _ in range(2)]
        else:
            initial_hidden = [[rng.randint(-128, 127) for _ in range(64)]
                              for _ in range(2)]
        vectors.append({"notes": list(rows[timestep]), "runs": list(runs),
                        "initial_hidden": initial_hidden})
    vector_doc = {
        "schema": "t64-neural-composer-gru-guest-vectors-v1",
        "evidence_class": "HOST_TEST_VECTOR_PREPARATION",
        "rights": "research-only-unverified; private held-out score-derived inputs",
        "source_export_sha256": hashlib.sha256(model_data).hexdigest(),
        "source_checkpoint_sha256": fp.header["source_checkpoint_sha256"],
        "source_manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "window_sha256": hashlib.sha256(b"".join(
            bytes(v for row in rows for v in row) for _, rows in windows)).hexdigest(),
        "seed": seed,
        "count": count,
        "vectors": vectors,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "guest_vectors.json"
    c_path = output_dir / "guest_vectors.c"
    json_path.write_text(json.dumps(vector_doc, sort_keys=True, indent=2) + "\n",
                         encoding="utf-8")
    notes = [v["notes"] for v in vectors]
    runs = [v["runs"] for v in vectors]
    hidden = [v["initial_hidden"] for v in vectors]
    c_source = [
        '#include "fixedpoint_gru.h"',
        "",
        f"const unsigned nc_guest_vector_count = {count};",
        f"const uint8_t nc_guest_notes[{count}][4] = {{\n{_c_rows(notes)}\n}};",
        f"const uint8_t nc_guest_runs[{count}][4] = {{\n{_c_rows(runs)}\n}};",
        f"const int8_t nc_guest_initial_hidden[{count}][2][64] = {{\n{_c_hidden(hidden)}\n}};",
        "",
    ]
    c_path.write_text("\n".join(c_source), encoding="utf-8")
    vector_doc["json_path"] = str(json_path)
    vector_doc["json_sha256"] = hashlib.sha256(json_path.read_bytes()).hexdigest()
    vector_doc["c_path"] = str(c_path)
    vector_doc["c_sha256"] = hashlib.sha256(c_path.read_bytes()).hexdigest()
    (output_dir / "guest_vectors_receipt.json").write_text(
        json.dumps(vector_doc, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return vector_doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-export", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261025)
    args = parser.parse_args()
    receipt = build_vectors(args.model_export, args.manifest, args.out,
                            count=args.count, seed=args.seed)
    print(json.dumps({k: v for k, v in receipt.items() if k != "vectors"},
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
