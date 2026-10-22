#!/usr/bin/env python3
"""Strict byte-level comparison of SOL10 control ROMs with path-length matched rebuilds.

Only ROM header checksum, embedded source-absolute-path, and ROM_BUILD_ID
string differences are allowed. All other differing bytes FAIL.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def diff_ranges(old: bytes, new: bytes) -> list[tuple[int, int]]:
    if len(old) != len(new):
        raise ValueError(f"ROM size mismatch: {len(old)} vs {len(new)}")
    result: list[tuple[int, int]] = []
    start = -1
    last = -1
    for pos, (a, b) in enumerate(zip(old, new)):
        if a != b:
            if start < 0:
                start = pos
            last = pos
        elif start >= 0:
            result.append((start, last + 1))
            start = -1
    if start >= 0:
        result.append((start, last + 1))
    return result


def permitted_regions(old: bytes, new: bytes, original: Path, replacement: Path,
                      old_id: str, new_id: str) -> list[tuple[int, int, str]]:
    if len(str(original)) != len(str(replacement)):
        raise ValueError("absolute source path lengths differ")
    permitted = [(0x10, 0x18, "header_checksum")]
    for label, a, b in [
        ("embedded_path", str(original).encode(), str(replacement).encode()),
        ("rom_build_id", old_id.encode(), new_id.encode()),
    ]:
        if len(a) != len(b):
            raise ValueError(label + " byte lengths differ")
        pos = 0
        count = 0
        while (idx := old.find(a, pos)) >= 0:
            if new[idx:idx + len(b)] != b:
                raise ValueError(f"{label} mismatched at {idx:#x}")
            permitted.append((idx, idx + len(a), label))
            count += 1
            pos = idx + len(a)
        if not count:
            raise ValueError(f"old ROM has no {label} substring")
    return permitted


def classify_binary_rom(old: Path, new: Path, original: Path, replacement: Path) -> dict:
    a, b = old.read_bytes(), new.read_bytes()
    m0 = json.loads((original / "manifest.json").read_text())
    m1 = json.loads((replacement / "manifest.json").read_text())
    permitted = permitted_regions(a, b, original, replacement,
                                  m0["rom_build_id"], m1["rom_build_id"])
    changed = diff_ranges(a, b)
    classified = []
    for low, high in changed:
        labels = sorted(set(label for begin, end, label in permitted
                            if begin <= low and high <= end))
        if not labels:
            raise ValueError(f"UNEXPLAINED ROM BYTE CHANGE at [{low:#x},{high:#x}): "
                             + a[low:high].hex() + " -> " + b[low:high].hex())
        classified.append({"start": low, "end_exclusive": high,
                           "bytes": high-low, "allowed_categories": labels})
    return {
        "old_rom_sha256": sha(old), "new_rom_sha256": sha(new),
        "differing_bytes": sum(x["bytes"] for x in classified),
        "differing_ranges": len(changed), "ranges": classified,
        "classification_strict_pass": True,
        "categories_present": sorted(set(k for e in classified for k in e["allowed_categories"])),
    }


def check(legacy: Path, off_standin: Path, off_real: Path, on_real: Path) -> dict:
    configs = [
        ("g3l2", legacy / "builds_standin_v2/g3l2", off_standin / "g3l2"),
        ("g4l2", legacy / "builds_standin_v2/g4l2", off_standin / "g4l2"),
        ("g5l2", legacy / "builds_real_g5l2_v1/g5l2", off_real / "g5l2"),
    ]
    out = []
    for name, original, rebuilt in configs:
        exp, exp2 = original / "expected.json", rebuilt / "expected.json"
        if exp.read_bytes() != exp2.read_bytes():
            raise ValueError(name + " expected.json changed")
        src0, src1 = original / "build/obj/fsroot", rebuilt / "build/obj/fsroot"
        assets = [a for a in src0.glob("*") if a.is_file()]
        if not assets or any(not (src1 / a.name).is_file() or
                             (src1 / a.name).read_bytes() != a.read_bytes() for a in assets):
            raise ValueError(name + " staged model asset bytes differ")
        compared = classify_binary_rom(original / f"x5v6_{name}.z64",
                                       rebuilt / f"x5v6_{name}.z64", original, rebuilt)
        out.append({"shape": name, "expected_sha256": sha(exp2),
                    "expected_bytes_exactly_equal": True,
                    "model_assets_exactly_equal": True, **compared})
    a, b = off_real / "g5l2", on_real / "g5l2"
    if (a / "expected.json").read_bytes() != (b / "expected.json").read_bytes():
        raise ValueError("g5l2 opt-in expected.json changed")
    optin = json.loads((b / "manifest.json").read_text()).get("vi_off")
    if not optin or optin.get("frozen_sim_sha256") != (
        "a90e538508673c21984dc2476b6f0ad2140be6e7d53b8c9f8de60657564fe545"
    ):
        raise ValueError("VI-off build missing frozen prediction")
    return {"schema": "t64_vi_off_build_strict_path_comparison_v2", "status": "passed",
            "evidence_class": "ANALYTIC/HOST-BUILD, not MEASURED-PHYS",
            "legacy_compares": out, "optin": optin,
            "g5l2_vi_off_rom_sha256": sha(b / "x5v6_g5l2.z64"),
            "g5l2_vi_off_expected_sha256": sha(b / "expected.json"),
            "warning": "Byte diffs limited to authenticated source path and build-ID substrings, plus header checksum."}


def main():
    p = argparse.ArgumentParser()
    for key in ("legacy", "off-standin", "off-real", "on-real", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = vars(p.parse_args())
    doc = check(a["legacy"], a["off_standin"], a["off_real"], a["on_real"])
    with a["out"].open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    for e in doc["legacy_compares"]:
        print(e["shape"], e["differing_bytes"], "bytes in", e["differing_ranges"],
              "allowed ranges; categories", e["categories_present"])
    print("PASS: zero unexplained byte differences, 3/3 expected and assets exact")


if __name__ == "__main__":
    main()
