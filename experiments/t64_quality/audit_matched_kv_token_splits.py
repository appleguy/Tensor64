#!/usr/bin/env python3
"""Read-only bounded train/validation exact-token collision spot-check.

Windows are full 64-token sequences, searched as native uint16 bytes. A clean
result is NOT proof of source-family independence, near-dedup or copyright.
"""
from __future__ import annotations
import argparse
import json
import mmap
from pathlib import Path
import sys

from experiments.t64_quality.prepare_matched_kv_runs import sha

SPLITS = ("fineweb", "tinystories", "instruct")


def check_pair(train: Path, val: Path, *, windows: int = 24, span_tokens: int = 64) -> dict:
    if windows < 1 or windows > 512 or span_tokens < 16 or span_tokens > 1024:
        raise ValueError("unsafe overlap-check size")
    if train.is_symlink() or val.is_symlink() or not train.is_file() or not val.is_file():
        raise ValueError("missing or symlink corpus")
    ts, vs, width = train.stat().st_size, val.stat().st_size, span_tokens * 2
    if not all(size % 2 == 0 and size >= width for size in (ts, vs)):
        raise ValueError("invalid uint16 corpus byte size")
    found = []
    offsets = []
    with train.open("rb") as tf, val.open("rb") as vf:
        with mmap.mmap(tf.fileno(), 0, access=mmap.ACCESS_READ) as tm:
            with mmap.mmap(vf.fileno(), 0, access=mmap.ACCESS_READ) as vm:
                for i in range(windows):
                    start = (i * (vs - width) // max(1, windows - 1)) // 2 * 2
                    window = vm[start:start + width]
                    idx = tm.find(window)
                    # Any exact token-aligned match is a collision; text is never emitted.
                    while idx >= 0 and idx % 2:
                        idx = tm.find(window, idx + 1)
                    offsets.append(start // 2)
                    if idx >= 0:
                        # Extend the collision over adjacent uint16 tokens without
                        # emitting source text. Bounds prevent unbounded audit work.
                        ta, va = idx, start
                        tb, vb = idx + width, start + width
                        extra = 0
                        while ta >= 2 and va >= 2 and extra < 100000 and tm[ta-2:ta] == vm[va-2:va]:
                            ta -= 2; va -= 2; extra += 1
                        extra = 0
                        while tb + 2 <= ts and vb + 2 <= vs and extra < 100000 and tm[tb:tb+2] == vm[vb:vb+2]:
                            tb += 2; vb += 2; extra += 1
                        content = vm[va:vb]
                        eos_markers = sum(content[z:z+2] == b"\x00\x00" for z in range(0, len(content), 2))
                        found.append({"val_token_offset": start // 2,
                                      "train_token_offset": idx // 2,
                                      "full_matching_start_val_token": va // 2,
                                      "full_matching_start_train_token": ta // 2,
                                      "full_matching_token_count": (vb - va) // 2,
                                      "eos_markers_in_full_match": eos_markers,
                                      "continuation_bounded": extra >= 100000})
    return {
        "train_tokens": ts // 2, "val_tokens": vs // 2,
        "window_token_count": span_tokens, "windows_checked": windows,
        "matches": found, "match_count": len(found), "val_token_offsets_sampled": offsets,
        "conclusion": "SAMPLED_EXACT_OVERLAP_FOUND" if found else "NO_SAMPLED_EXACT_OVERLAP_NOT_PROOF_OF_DISJOINTNESS",
    }


def audit(queue_path: Path, samples: int, span: int) -> dict:
    queue = json.loads(queue_path.read_text(encoding="utf8"))
    jobs = queue["jobs"]
    argv = jobs[0]["trainer_argv"]
    directory = Path(argv[argv.index("--data-dir") + 1])
    pairs = {}
    for name in SPLITS:
        train, val = directory / ("train_" + name + ".bin"), directory / ("val_" + name + ".bin")
        for file in (train, val):
            expected = queue["source_data_pins"][file.name]
            if file.stat().st_size != expected["bytes"] or sha(file) != expected["sha256"]:
                raise ValueError("source pin mismatch: " + file.name)
        pairs[name] = check_pair(train, val, windows=samples, span_tokens=span)
    return {
        "schema": "t64-kv-split-window-audit-v1", "queue_sha256": sha(queue_path),
        "read_only": True, "samples_per_source": samples, "window_tokens": span,
        "results": pairs, "overlap_detected": any(p["match_count"] for p in pairs.values()),
        "split_integrity_proven": False, "training_admission": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--windows", type=int, default=24)
    p.add_argument("--span-tokens", type=int, default=64)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("create-only output exists")
    result = audit(a.queue, a.windows, a.span_tokens)
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True); f.write("\n")
    for name, summary in result["results"].items():
        print(name, summary["match_count"], "sampled exact matches", "out of",
              summary["windows_checked"])
    print("SPLIT_OVERLAP_FLAG" if result["overlap_detected"] else "SAMPLED_OVERLAP_NOT_OBSERVED",
          "ADMISSION_NOT_GRANTED")
    raise SystemExit(3 if result["overlap_detected"] else 0)


if __name__ == "__main__":
    main()
