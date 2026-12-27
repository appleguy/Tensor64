"""Prepare two S1 shape probes for tools/profile_training.py. Invented IDs only."""
import argparse
from pathlib import Path

import numpy as np

from n1data.matched import PACKING, VOCABS
from training.identity import atomic_json, check_arm, check_data, sha256_bytes, sha256_file
from training.longrun import prepare


def prepare_profiles(base: Path, root: Path):
    # Both arms get exactly two equal-length fake members per row. This measures
    # projection, loss and optimizer costs, not real occupancy or English quality.
    rows = 32 * 64
    folder = root / "synthetic"
    folder.mkdir(parents=True)
    ids = np.arange(2 * rows, dtype="<u4")
    members = np.column_stack((ids, np.zeros_like(ids), np.full_like(ids, 255)))
    np.save(folder / "members.npy", members)
    np.save(folder / "row_ptr.npy", np.arange(0, 2 * rows + 1, 2, dtype="<u4"))
    for key, v in VOCABS.items():
        values = np.random.default_rng(181218).integers(8, v.size, size=(rows, 512), dtype="<u2")
        values[:, 255::256] = v.eos
        np.save(folder / f"{key}.ids.npy", values)
        np.save(folder / f"{key}.lengths.npy", np.full(2 * rows, 256, dtype="<u2"))
    files = {f.name: sha256_file(f) for f in folder.glob("*.npy")}
    manifest = folder / "manifest.json"
    atomic_json(manifest, dict(format=PACKING, synthetic=True, start_row=0, rows=rows,
                source_sha256=sha256_bytes(b"synthetic uniform IDs, seed 181218, two members of 256"),
                stream_sha256=files["members.npy"], files=files,
                tokenizers={k: v.sha256 for k, v in VOCABS.items()}))
    for key in VOCABS:
        arm = root / key
        recipe = arm / "next.json"
        atomic_json(recipe, dict(env={}, parent_step=None, looks=[32], stop=32, checkpoint_every=32,
                    comparison=f"s1.synthetic.{key}", micro_rows=16,
                    matched=dict(path=str(folder), manifest_sha256=sha256_file(manifest), tokenizer=key)))
        prepare(base, recipe, arm)
        resolved = check_arm(arm / "arm")["resolved"]
        check_data(folder, resolved)
        print(key, resolved["run_id"], resolved["data_sha"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s1_arm", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    prepare_profiles(args.s1_arm, args.root.resolve())
