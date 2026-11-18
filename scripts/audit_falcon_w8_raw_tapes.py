#!/usr/bin/env python3
"""Offline comparison of pinned Falcon full-prompt raw-SD transcripts; never uploads."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from .audit_falcon_w8_testfs import compare
    from .falcon_sd_bank_capture import verify_bank_capture
else:
    from audit_falcon_w8_testfs import compare
    from falcon_sd_bank_capture import verify_bank_capture

BANK = "ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1"
ARTIFACTS = ("rom", "verifier_rom", "bank_log", "sram", "oracle")
BYTE_INPUTS = frozenset(("bank_log", "sram", "oracle"))


def audit(paths, pins):
    contents, hashes = {}, {}
    for name in ARTIFACTS:
        if name in BYTE_INPUTS:
            contents[name] = paths[name].read_bytes()
            hashes[name] = hashlib.sha256(contents[name]).hexdigest()
        else:
            with paths[name].open("rb") as artifact:
                hashes[name] = hashlib.file_digest(artifact, "sha256").hexdigest()
        if hashes[name] != pins[name]:
            raise ValueError(f"{name} does not match its independently supplied pin")
    if hashes["rom"] == hashes["verifier_rom"]:
        raise ValueError("decoder and verifier ROM must be different artifacts")
    if not contents["bank_log"].endswith(b"\n"):
        raise ValueError("bank log does not end at a complete transport line")
    verify_bank_capture(contents["bank_log"], lba=10000000, sectors=201848, bank_sha=BANK)
    result = compare(contents["sram"], contents["oracle"], context=64, max_prompt=19,
                     prompt_index=1, prompt_tokens=14, raw_sd=True)
    result.update(sha256=hashes, bank_sha256=BANK, card_identity_verified=False,
                  exclusive_admission_verified=False, capture_origin_verified=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARTIFACTS:
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=Path, required=True)
        parser.add_argument(flag + "-sha256", required=True)
    args = vars(parser.parse_args())
    try:
        result = audit(args, {name: args[name + "_sha256"] for name in ARTIFACTS})
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"No raw tape receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, indent=2))
    return int(result["first_divergence"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
