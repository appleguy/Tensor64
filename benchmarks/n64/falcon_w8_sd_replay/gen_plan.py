"""Generate the exact read-only SD replay plan from the frozen command trace."""
import argparse
import hashlib
import json
from pathlib import Path


def unpack(trace, receipt):
    if hashlib.sha256(trace).hexdigest() != receipt["trace_sha256"]:
        raise ValueError("wrong ordered trace")
    parts = [*receipt["calibration_slices"], receipt["heldout_slice"]]
    lines = trace.splitlines(keepends=True)
    by_window = {}
    for line in lines:
        w, phase, read, lba, sectors, skip, useful, direct = map(int, line.split(b","))
        by_window.setdefault(w, []).append((read, (lba, sectors, skip, useful, direct), line))
    selections = []
    for part in parts:
        items = [(cmd, line) for read, cmd, line in by_window[part["window"]]
                 if part["read_first"] <= read <= part["read_last"]]
        count = len(items)
        payload = b"".join(line for _, line in items)
        if count != part["commands"] or hashlib.sha256(payload).hexdigest() != part["command_rows_sha256"]:
            raise ValueError("replay slice mismatch")
        for (lba, sectors, skip, useful, direct), _ in items:
            if (not 0 <= lba < 2**32 or not 1 <= sectors <= 16
                    or not 0 <= skip < 512 or not 1 <= useful <= sectors * 512 - skip
                    or direct not in (0, 1) or (direct and (skip or useful != sectors * 512))):
                raise ValueError("invalid packed SD command")
        selections.append((part, [cmd for cmd, _ in items]))
    if [p["window"] for p, _ in selections] != [1, 1, 1, 1, 31]:
        raise ValueError("changed calibration or holdout window cohort")
    return selections


def generate(trace, raw_receipt):
    receipt = json.loads(raw_receipt)
    selections = unpack(trace, receipt)
    lines = [f'#define REPLAY_PLAN_SHA "{hashlib.sha256(raw_receipt).hexdigest()}"',
             "static const cmd_t commands[] = {"]
    parts = []
    offset = 0
    for part, cmds in selections:
        for lba, sectors, skip, useful, direct in cmds:
            lines.append(f"  {{{lba}u, {skip}u, {useful}u, {sectors}u, {direct}u}},")
        parts.append('  {"%s", %du, %du, 0x%su, 0x%su},' % (
            part["name"], offset, len(cmds), part["ordered_sector_crc32"], part["ordered_useful_crc32"]))
        offset += len(cmds)
    return "\n".join(lines + ["};", "static const part_t parts[] = {", *parts, "};", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("receipt", type=Path)
    args = cli.parse_args()
    print(generate(args.trace.read_bytes(), args.receipt.read_bytes()), end="")
