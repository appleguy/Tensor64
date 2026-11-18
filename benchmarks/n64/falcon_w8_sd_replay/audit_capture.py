"""Reject incomplete or mismatched SD replay logs; never provides physical attestation."""
import argparse
import hashlib
import json
from pathlib import Path
import re

PREFIX = "T64SDREPLAY,"
ROW = re.compile(
    r"ROW,part=(\d+),name=([a-z_]+),timed=(\d+),checked=(\d+),raw=(\d+),"
    r"wrapper=(\d+),sector=([0-9a-f]{8}),useful=([0-9a-f]{8}),timed_rc=0,check_rc=0"
)


def verify(log, raw_plan):
    plan = json.loads(raw_plan)
    rows = [line[len(PREFIX):] for line in log.splitlines() if line.startswith(PREFIX)]
    parts = [*plan["calibration_slices"], plan["heldout_slice"]]
    sig = hashlib.sha256(raw_plan).hexdigest()
    if (len(rows) != len(parts) + 2 or rows[0] != f"BEGIN,plan={sig},parts={len(parts)},tick_hz=46875000"
            or rows[-1] != "END,pass=1"):
        raise ValueError("missing terminal, duplicate markers or unsupported clock/plan")
    verified = []
    for i, (line, part) in enumerate(zip(rows[1:-1], parts)):
        match = ROW.fullmatch(line)
        if match is None:
            raise ValueError("failed or malformed transport row")
        index, name, timed, checked, raw, wrapper, sector, useful = match.groups()
        if ((int(index), name, int(timed), int(checked), sector, useful) !=
                (i, part["name"], part["commands"], part["commands"],
                 part["ordered_sector_crc32"], part["ordered_useful_crc32"])
                or not 0 < int(raw) <= int(wrapper)):
            raise ValueError("transport order, count, timing or integrity mismatch")
        verified.append(dict(name=name, commands=int(timed), raw_ticks=int(raw), wrapper_ticks=int(wrapper)))
    return dict(plan_sha256=sig, parts=verified, physical_attestation=False,
                scope="timed sums for synthetic transport destinations, CRCs from separate untimed pass")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    cli.add_argument("plan", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.log.read_text(), args.plan.read_bytes()), sort_keys=True, indent=2))
