"""Verify the pinned, standalone Falcon W8 cart-tokenizer Ares run offline."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from scripts.audit_falcon_w8_testfs import INIT_PREFIX, PROMPT_PREFIX, STACK_FLOOR, compare
from scripts.verify_falcon_w8_rom_bank import require

ROM = "1b20956d39f57015b6857665d6e1b0b7f6fd9292449fe9ad2ee460f50997262b"
LAUNCH = "1fa837d845737677b3dfb1268acd5544c3bd823a78d32027d3b7be6eb614e589"
ORACLE = "45fc7a17c2e3deb8a8e2bebe10eab4184027ff9ac2c79d8c4c3b91e3eb476672"
CART_PREFIX = "T64BENCH,W8_PROMPT_CART,"
CART = re.compile(CART_PREFIX + r"index=1,ids=14,base=1006a2a0,extent=1506868,"
                  r"init_reads=2,init_bytes=40,encode_reads=116,encode_bytes=42116,"
                  r"sp=([0-9a-f]{8}),stack_free=([0-9]+)")


def check_output(sram, oracle):
    result = compare(sram, oracle, context=64, max_prompt=19, prompt_index=1, prompt_tokens=14)
    require((result["ids_match"], result["crc_match"], result["first_divergence"]) ==
            (32, 32, None), "C sampler parity mismatch: " + str(result["first_divergence"]))
    size = int.from_bytes(sram[8:12], "big")
    lines = sram[16:16 + size].decode("utf-8").splitlines()
    init, = (i for i, row in enumerate(lines) if row.startswith(INIT_PREFIX))
    prompt, = (i for i, row in enumerate(lines) if row.startswith(PROMPT_PREFIX))
    markers = [(i, row) for i, row in enumerate(lines) if row.startswith(CART_PREFIX)]
    require(len(markers) == 1 and init < markers[0][0] < prompt,
            "expected one runtime cart marker between init and prompt")
    evidence = CART.fullmatch(markers[0][1])
    require(evidence is not None, "cart marker disagrees with linked extent or exact host PI replay")
    sp, free = int(evidence[1], 16), int(evidence[2])
    require(sp % 8 == 0 and free == sp - STACK_FLOOR and 32768 <= free <= 65536,
            "unsafe tokenizer stack reserve")
    result["runtime_cart"] = {"base": "0x1006a2a0", "bytes": 1506868, "fresh_ids_matched": 14,
                              "init_reads": 2, "init_bytes": 40, "encode_reads": 116,
                              "encode_bytes": 42116, "sp": f"0x{sp:08x}", "stack_free": free}
    result["scope"] = ("exact one-shot Ares TestFS runtime cart prompt and C sampler parity; "
                       "not raw SD, physical timings, or hardware")
    return result


def check_lifecycle(start, terminal, sram_hash):
    require(start["launch_sha256"] == terminal["launch_sha256"] == LAUNCH
            and start["pid"] == terminal["pid"] == 83834,
            "run lifecycle does not match the pinned one-shot launch")
    require(terminal["rc"] == 0 and terminal["timed_out"] is False
            and 0 < terminal["elapsed_seconds"] <= 1900,
            "Ares did not exit successfully within its run bound")
    require(terminal["sram_sha256"] == sram_hash, "SRAM differs from terminal receipt")


def audit(run):
    def sha(data):
        return hashlib.sha256(data).hexdigest()

    with (run / "candidate.z64").open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == ROM,
                "ROM differs from pin")
    require(sha((run / "launch.json").read_bytes()) == LAUNCH, "launch differs from pin")
    oracle = (run / "expected_32.txt").read_bytes()
    require(sha(oracle) == ORACLE, "native oracle differs from pin")
    sram = (run / "capture.sram").read_bytes()
    sram_hash = sha(sram)
    check_lifecycle(json.loads((run / "start.json").read_bytes()),
                    json.loads((run / "terminal.json").read_bytes()), sram_hash)
    return dict(check_output(sram, oracle), rom_sha256=ROM, launch_sha256=LAUNCH,
                oracle_sha256=ORACLE, sram_sha256=sram_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.run)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"No runtime prompt parity: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
