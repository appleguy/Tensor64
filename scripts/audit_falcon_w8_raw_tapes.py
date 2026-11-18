#!/usr/bin/env python3
"""Offline comparison of pinned Falcon full-prompt raw-SD transcripts; never uploads."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_falcon_w8_testfs import compare, INIT_PREFIX, PROMPT_PREFIX, STACK_FLOOR
    from .falcon_sd_bank_capture import verify_bank_capture
else:
    from audit_falcon_w8_testfs import compare, INIT_PREFIX, PROMPT_PREFIX, STACK_FLOOR
    from falcon_sd_bank_capture import verify_bank_capture

BANK = "ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1"
RUNTIME_ROM = "9fb1f1a00e3c940af9c6b9f208a536bd60844e0cf5aed6c4e049b50972e5c2e1"
RUNTIME_ORACLE = "45fc7a17c2e3deb8a8e2bebe10eab4184027ff9ac2c79d8c4c3b91e3eb476672"
CART_PREFIX = "T64BENCH,W8_PROMPT_CART,"
CART = re.compile(CART_PREFIX + r"index=1,ids=14,base=1006a3b0,extent=1506868,"
                  r"init_reads=2,init_bytes=40,encode_reads=116,encode_bytes=42116,"
                  r"sp=([0-9a-f]{8}),stack_free=([0-9]+)")
ARTIFACTS = ("rom", "verifier_rom", "bank_log", "sram", "oracle")
BYTE_INPUTS = frozenset(("bank_log", "sram", "oracle"))


def payload(sram):
    size = int.from_bytes(sram[8:12], "big")
    return sram[16:16 + size]


def runtime_cart(sram):
    # Called only after compare() established a complete, well-formed capture.
    lines = payload(sram).decode("utf-8").split("\n")[:-1]
    init, = (i for i, row in enumerate(lines) if row.startswith(INIT_PREFIX))
    prompt, = (i for i, row in enumerate(lines) if row.startswith(PROMPT_PREFIX))
    markers = [(i, row) for i, row in enumerate(lines) if row.startswith(CART_PREFIX)]
    if len(markers) != 1 or not init < markers[0][0] < prompt:
        raise ValueError("expected one raw runtime cart marker between init and prompt")
    match = CART.fullmatch(markers[0][1])
    if not match:
        raise ValueError("raw runtime cart marker differs from linked PI replay")
    sp, space = int(match[1], 16), int(match[2])
    if sp % 8 or space != sp - STACK_FLOOR or not 32768 <= space <= 65536:
        raise ValueError("unsafe raw runtime cart stack reserve")
    return dict(base="0x1006a3b0", bytes=1506868, fresh_ids_matched=14,
                init_reads=2, init_bytes=40, encode_reads=116, encode_bytes=42116,
                sp=f"0x{sp:08x}", stack_free=space)


def audit(paths, pins, *, runtime_prompt=False):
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
    if runtime_prompt and (hashes["rom"], hashes["oracle"]) != (RUNTIME_ROM, RUNTIME_ORACLE):
        raise ValueError("runtime-prompt ROM and C oracle do not match the fixture pins")
    if not contents["bank_log"].endswith(b"\n"):
        raise ValueError("bank log does not end at a complete transport line")
    verify_bank_capture(contents["bank_log"], lba=10000000, sectors=201848, bank_sha=BANK)
    result = compare(contents["sram"], contents["oracle"], context=64, max_prompt=19,
                     prompt_index=1, prompt_tokens=14, raw_sd=True)
    if runtime_prompt:
        result["runtime_cart"] = runtime_cart(contents["sram"])
    elif hashes["rom"] == RUNTIME_ROM or any(
            line.startswith(CART_PREFIX.encode()) for line in payload(contents["sram"]).split(b"\n")):
        raise ValueError("cart tokenizer capture requires the runtime-prompt profile")
    result.update(sha256=hashes, bank_sha256=BANK, card_identity_verified=False,
                  exclusive_admission_verified=False, capture_origin_verified=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARTIFACTS:
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=Path, required=True)
        parser.add_argument(flag + "-sha256", required=True)
    parser.add_argument("--runtime-prompt", action="store_true")
    args = vars(parser.parse_args())
    try:
        result = audit(args, {name: args[name + "_sha256"] for name in ARTIFACTS},
                       runtime_prompt=args["runtime_prompt"])
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"No raw tape receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, indent=2))
    return int(result["first_divergence"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
