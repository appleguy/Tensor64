#!/usr/bin/env python3
"""Make a verification-only view of the five pinned G2-B panels."""
import argparse
import hashlib
import json
from pathlib import Path
from train import file_sha

NAMES = ("gate_panel.jsonl", "reserve_retry_panel.jsonl", "sampler_selection_panel.jsonl",
         "diagnostic_panel.jsonl", "should_terminate_eos.jsonl")
MANIFEST_SHA = "471cb4c48d4fc344e8ec5d9ebb90956fd165b52694b32ebb0677016c01697801"


def main(root, output):
    manifest = root / "MANIFEST.sha256"
    if file_sha(manifest) != MANIFEST_SHA:
        raise ValueError("panel manifest changed")
    pins = {line.split()[1]: line.split()[0] for line in manifest.read_text().splitlines()}
    counts = {}
    with output.open("x", encoding="utf-8") as out:
        for name in NAMES:
            path = root / name
            if file_sha(path) != pins[name]:
                raise ValueError(f"panel changed: {name}")
            counts[name] = 0
            for line in path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                for field in ("question", "neutral_reference", "ultra_reference"):
                    text = item[field]
                    if not isinstance(text, str):
                        raise ValueError(f"non-text {name} {field}")
                    out.write(json.dumps({"role": "PANEL", "text": text,
                        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}, ensure_ascii=False) + "\n")
                    counts[name] += 1
    print(json.dumps({"manifest_sha256": MANIFEST_SHA, "counts": counts, "view_sha256": file_sha(output)}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    main(a.root, a.output)
