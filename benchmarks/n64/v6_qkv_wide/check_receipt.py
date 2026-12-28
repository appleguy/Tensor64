"""Replay both diagnostics against the pinned concurrent lifetime checker."""
import argparse
import json
from pathlib import Path

from emit import ARM_ORDER, donor, donor_source, for_wide, once


def validate(lines, mode):
    src = for_wide(donor_source("check_receipt.py"))
    src = once(src, "from emit import ARM_ORDER, layer, once, pinned_layer", "")
    src = once(src, "def validate(lines,mode):", "def validate(lines,mode,diagnostic):")
    src = once(src, 'parsed["cases"][9]', 'parsed["cases"][diagnostic]')
    src = once(src, '"V6QW,CASE,id=9,"', 'f"V6QW,CASE,id={diagnostic},"')
    src = once(src, "[(9,b) for b in range(16)]", "[(diagnostic,b) for b in range(16)]")
    scope = dict(ARM_ORDER=ARM_ORDER, layer=donor.layer, once=once,
                 pinned_layer=donor.pinned_layer, __name__="concurrent_checker")
    exec(src, scope)
    fields = scope["fields"]
    rows = [fields(line) for line in lines if line.startswith("V6QW,ASYNC,")]
    if [(row["id"], row["band"]) for row in rows] != [
        (case, band) for case in (8, 9) for band in range(16)
    ]:
        raise ValueError("wrong ASYNC diagnostic sequence")
    parsed = []
    for case in (8, 9):
        selected = [line for line in lines if not line.startswith("V6QW,ASYNC,")
                    or fields(line)["id"] == case]
        parsed.append(scope["validate"](selected, mode, case))
    return dict(parsed[0], async_jobs=parsed[0]["async_jobs"]+parsed[1]["async_jobs"],
                same_slot=parsed[0]["same_slot"]+parsed[1]["same_slot"],
                disjoint_pi=parsed[0]["disjoint_pi"]+parsed[1]["disjoint_pi"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--mode", choices=("fallback", "image_c"), default="fallback")
    args = cli.parse_args()
    print(json.dumps(validate(args.receipt.read_text(errors="replace").splitlines(), args.mode), indent=2))
