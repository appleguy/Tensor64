"""Emit a ROM header from the pinned equal-LBA Falcon W8 calibration receipt."""
import hashlib
import json
from pathlib import Path
import sys

SECTORS, SECTOR_BYTES = 16, 512


def header(raw):
    plan = json.loads(raw)
    cases = plan["cases"]
    if plan["pi_dom1"] != [5, 4, 15, 0] or not cases or len(cases) > 32:
        raise ValueError("unexpected timing or case count")
    lines = []
    for i, case in enumerate(cases):
        lba, offset, size = (case[k] for k in ("lba", "useful_offset", "useful_bytes"))
        if (case["case"] != i or case["sectors"] != SECTORS
                or not 0 < lba <= 2**32 - SECTORS
                or not 0 <= offset < SECTOR_BYTES
                or not 0 < size <= SECTORS * SECTOR_BYTES - offset
                or (case["original_direct"] and (offset or size != SECTORS * SECTOR_BYTES))):
            raise ValueError(f"invalid geometry at case {i}")
        crcs = []
        for k in ("sector_crc32", "useful_crc32"):
            value = case[k]
            if len(value) != 8 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"invalid {k} at case {i}")
            crcs.append(f"0x{value}u")
        lines.append(f"    {{{lba}u, {offset}u, {size}u, {', '.join(crcs)}}},")
    return "\n".join([
        "/* Generated from falcon_w8_calibration_cases_receipt.json. */",
        f'#define CASE_PLAN_SHA "{hashlib.sha256(raw).hexdigest()}"',
        f"#define SECTORS {SECTORS}u",
        f"#define SECTOR_BYTES {SECTOR_BYTES}u",
        "static const sd_case_t cases[] = {", *lines, "};", "",
    ])


if __name__ == "__main__":
    sys.stdout.write(header(Path(sys.argv[1]).read_bytes()))
