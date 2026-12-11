#!/usr/bin/env python3
"""Build the upload bundle for one 400M-token fade-in run (about 320 MB).

  python3 tools/make_bundle.py            # uses bundle/data/*.bin already pulled from flux
  python3 tools/make_bundle.py --slice    # also pull the per-source prefix slices from flux

Only the token prefixes the baseline MixLoader actually reads are shipped, plus
val-all.bin and the code. Nothing else leaves our hosts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("T64_RUNPOD_ROOT") or Path(__file__).resolve().parents[1])
BUNDLE = ROOT / "bundle"
TRAINER = ROOT / "trainer"
FLUX_DATA = "~/t64/c2k-data/bins2k"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "flux"]
TOK_STEP = 16 * 4 * 512


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def slice_plan(steps: int) -> dict:
    """Exact per-source byte needs from the trainer's MixLoader draw sequence (seed 0)."""
    import numpy as np
    mix = json.loads((TRAINER / "mix.json").read_text())
    w = np.array([m["weight"] for m in mix], float)
    w /= w.sum()
    rng = np.random.default_rng(0)
    cnt = np.zeros(len(mix), int)
    for _ in range(steps * 4):
        cnt[int(rng.choice(len(mix), p=w))] += 1
    plan = {}
    for m, c in zip(mix, cnt):
        plan[m["name"]] = dict(draws=int(c), need_bytes=int(c) * 8192 * 2 + 8706 * 2,
                               file=f"train-{m['name']}.bin")
    return plan


def pull_slices(plan: dict) -> None:
    (BUNDLE / "data").mkdir(parents=True, exist_ok=True)
    for name, d in plan.items():
        out = BUNDLE / "data" / d["file"]
        mb = (d["need_bytes"] + (1 << 20) - 1) // (1 << 20) + 1
        if out.exists() and out.stat().st_size >= d["need_bytes"]:
            print(f"have {out.name} {out.stat().st_size/1e6:.0f} MB")
            continue
        print(f"pull {name} {mb} MB")
        with out.open("wb") as f:
            subprocess.run(SSH + [f"dd if={FLUX_DATA}/{d['file']} bs=1M count={mb} status=none"],
                           stdout=f, check=True)
    v = BUNDLE / "data" / "val-all.bin"
    if not v.exists():
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"flux:{FLUX_DATA}/val-all.bin", str(v)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", action="store_true")
    ap.add_argument("--steps", type=int, default=400_000_000 // TOK_STEP)
    a = ap.parse_args()
    plan = slice_plan(a.steps)
    if a.slice:
        pull_slices(plan)

    # code
    code = BUNDLE / "code"
    if code.exists():
        shutil.rmtree(code)
    code.mkdir(parents=True)
    shutil.copy(TRAINER / "train_c2k_canonical.py", code / "train_c2k_canonical.py")
    for d in ("scripts", "experiments", "arms", "tests"):
        shutil.copytree(TRAINER / d, code / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "pod" / "run_pod.sh", code / "run_pod.sh")

    # pod mix: same weights and order, pod paths
    mix = json.loads((TRAINER / "mix.json").read_text())
    for m in mix:
        m["path"] = f"/workspace/t64/data/{Path(m['path']).name}"
    (BUNDLE / "data" / "mix-pod.json").write_text(json.dumps(mix, indent=1))

    # manifest: raw hashes, verified on the pod after decompression
    manifest = {"steps": a.steps, "tokens": a.steps * TOK_STEP, "plan": plan,
                "raw_sha256": {}, "files": []}
    for name, d in plan.items():
        p = BUNDLE / "data" / d["file"]
        if not p.exists():
            raise SystemExit(f"missing {p}")
        manifest["raw_sha256"][d["file"]] = sha256(p)
        z = BUNDLE / "data" / (d["file"] + ".zst")
        if not z.exists() or z.stat().st_mtime < p.stat().st_mtime:
            subprocess.run(["zstd", "-q", "-T8", "-12", "-f", str(p), "-o", str(z)], check=True)
        manifest["files"].append({"name": d["file"], "bytes": p.stat().st_size,
                                  "need_bytes": d["need_bytes"],
                                  "zst_bytes": z.stat().st_size, "zst_sha256": sha256(z)})
    manifest["raw_sha256"]["val-all.bin"] = sha256(BUNDLE / "data" / "val-all.bin")
    (BUNDLE / "data" / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))

    raw = sum(f["bytes"] for f in manifest["files"]) + (BUNDLE / "data" / "val-all.bin").stat().st_size
    zst = sum(f["zst_bytes"] for f in manifest["files"])
    print(f"raw {raw/1e6:.0f} MB -> zstd {zst/1e6:.0f} MB ({zst/raw:.2%})")
    for f in manifest["files"]:
        print(f"  {f['name']:22s} {f['bytes']/1e6:7.1f} -> {f['zst_bytes']/1e6:6.1f} MB")

    tar = BUNDLE / "bundle.tar"
    if tar.exists():
        tar.unlink()
    items = ["code", "data/mix-pod.json", "data/val-all.bin", "data/MANIFEST.json"] + \
            [f"data/{f['name']}.zst" for f in manifest["files"]]
    subprocess.run(["tar", "-cf", str(tar), "-C", str(BUNDLE), *items], check=True)
    print(f"bundle.tar {tar.stat().st_size/1e6:.1f} MB sha256={sha256(tar)}")


if __name__ == "__main__":
    main()
