"""Fail closed on incomplete or corrupt SD16 captures; emit measured pairs only."""
import argparse
import hashlib
import json
from pathlib import Path

ROUNDS = 4


def audit(log, raw):
    plan = json.loads(raw)
    cases = plan["cases"]
    parsed = []
    for line in log.splitlines():
        if not line.startswith("T64SD16,"):
            continue
        _, kind, *fields = line.split(",")
        pairs = [x.split("=", 1) for x in fields]
        row = dict(pairs)
        if len(row) != len(fields):
            raise ValueError("duplicate field")
        parsed.append((kind, row))
    expected = len(cases) * ROUNDS * 2
    start = dict(plan=hashlib.sha256(raw).hexdigest(), cases=str(len(cases)),
                 rounds=str(ROUNDS), tick_hz="46875000")
    if (len(parsed) != expected + 2 or parsed[0] != ("BEGIN", start)
            or parsed[-1] != ("END", {"pass": "1", "reason": "none", "samples": str(expected)})):
        # Compare END exactly; no incomplete captures or diagnostic failures.
        raise ValueError("incomplete, failed, or wrong-plan run")
    rows = []
    for j, (kind, row) in enumerate(parsed[1:-1]):
        i, within = divmod(j, ROUNDS * 2)
        r, pos = divmod(within, 2)
        case = cases[i]
        arm = "direct" if pos == r % 2 else "bounce"
        wanted = dict(case=str(i), round=str(r), pos=str(pos), arm=arm,
                      lba=str(case["lba"]), sector=case["sector_crc32"],
                      useful=case["useful_crc32"], rc="0")
        keys = ("cart", "raw", "wrapper")
        if kind != "ROW" or {k: v for k, v in row.items() if k not in keys} != wanted:
            raise ValueError(f"bad CRC, metadata, return code or ordering at row {j}")
        counts = [int(row[k]) for k in keys]
        if not 0 < counts[0] <= counts[1] <= counts[2] < 2**32:
            raise ValueError(f"unreconciled timing at row {j}")
        rows.append(dict(case=i, round=r, arm=arm, **dict(zip(keys, counts))))
    return dict(scope="warmed equal-LBA sample; not token latency", tick_hz=46875000,
                plan_sha256=start["plan"], rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("plan", type=Path)
    a = cli.parse_args()
    print(json.dumps(audit(a.capture.read_text(), a.plan.read_bytes()), indent=2))
