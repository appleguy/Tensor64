"""Validate V6KV's functional receipts without using Ares as a timing donor."""
import argparse
import json
from pathlib import Path

PREFIX = "V6KV"
ARMS = "cpllpcpcllcp"
GEOMETRY = (
    ("k2", 0x100C1200, 0x27DF00, 28416),
    ("k3", 0x100C8100, 0x477F00, 28416),
    ("v0", 0x100CF000, 0x641F00, 52224),
    ("v1h", 0x100E0000, 0x654300, 34816),
    ("v1l", 0x100DBC00, 0x64FF00, 17408),
)


def require(check, label):
    if not check:
        raise ValueError(label)


def validate(lines, mode):
    def records():
        for line in lines:
            if not line.startswith(PREFIX + ","):
                continue
            _, kind, *fields = line.strip().split(",")
            row = dict(pair.split("=", 1) for pair in fields)
            require(len(fields) == len(row), f"duplicate {kind} field")
            yield kind, row

    def take(kind, **expected):
        current, row = next(rows, ("EOF", {}))
        require(current == kind, f"expected {kind}, got {current}")
        for key, value in expected.items():
            require(row[key] == str(value), f"{kind}.{key}: {row[key]} != {value}")
        return row

    rows = iter(records())
    take("IMAGE", mode=mode, ok=1)
    take("BOOT", build="v6kvs28", schema=1, memory=8388608, cases=len(ARMS))
    take("PLAN", arms=ARMS, rows=64, cols=768, seam=32, k_bytes=28416, v_bytes=52224)
    for part, src, dst, size in GEOMETRY:
        row = take("GEOM", part=part, bytes=size, wr_len=size-1)
        require(int(row["src"], 16) == src and int(row["dst"], 16) == dst, part)

    cases = []
    for i, arm in enumerate(ARMS):
        profile = take("PROFILE", id=i, mode=mode, ok=1)
        require(profile["boot"] == profile["restored"], f"{i} restore")
        if mode == "image_c":
            for key, tag in (("fast_on", 0x5B06), ("fast_end", 0x5B06), ("fast_off", 0x5B00)):
                require(int(profile[key], 16) >> 16 == tag, f"{i} {key}")
        else:
            require(profile["boot"] == profile["data"], f"{i} fallback")

        case = take("CASE", id=i, arm=arm)
        stamp = int(case["start"])

        def relative(row, key):
            return (int(row[key])-stamp) & 0xFFFFFFFF

        def order(*marks):
            require(list(marks) == sorted(marks) and marks[-1] < 0x80000000,
                    f"{i} inconsistent timing {marks}")

        c = {key: relative(case, key) for key in (
            "k2_lo", "k2_hi", "k3_lo", "k3_hi", "v_first_lo", "v_first_hi",
            "v_last_lo", "v_last_hi", "seam_lo", "seam_hi", "ready", "end",
        )}
        hit = int(case["hit"])
        status = int(case["seam_status"])
        require(not status & 4, f"{i} PI error at sample")
        require(hit == int(arm != "c" and not status & 3), f"{i} sample result")
        require(arm != "c" or status == 0, f"{i} control status field")
        trans = {}
        for part in ("k3", "v1h", "v1l"):
            row = take("PI", id=i, part=part)
            require(not int(row["status"]) & 4, f"{i} {part} issue status")
            a = {key: relative(row, key) for key in ("issue", "len", "join", "idle", "end")}
            order(*a.values())
            trans[part] = a
        k, high, low = (trans[part] for part in ("k3", "v1h", "v1l"))
        order(0, k["issue"], k["len"], c["k2_lo"], c["k2_hi"], k["join"],
              k["end"], c["k3_lo"], c["k3_hi"], c["ready"], c["end"])
        order(k["end"], high["issue"], high["end"], low["issue"], low["end"], c["ready"])
        order(c["k2_hi"], c["v_first_lo"], c["v_first_hi"], c["seam_lo"],
              c["seam_hi"], c["v_last_lo"], c["v_last_hi"], c["ready"])
        if arm != "p":
            order(c["k3_hi"], high["issue"], high["len"], c["v_first_lo"])
        else:
            order(high["len"], c["k3_lo"])
            if hit:
                require(k["join"] == c["seam_lo"], f"{i} K3 sample reuse")
                order(c["seam_hi"], k["idle"], c["k3_hi"], c["v_last_lo"])
            else:
                order(c["v_last_hi"], k["join"])
        if arm == "l" and hit:
            require(high["join"] == c["seam_lo"], f"{i} high sample reuse")
            order(c["seam_hi"], high["idle"], low["len"], c["v_last_lo"])
        else:
            order(c["v_last_hi"], high["join"])
        take("CHECK", id=i, kraw_bad=0, kout_bad=0, vout_bad=0, bytes_bad=0,
             guard_bad=0, dmem_bad=0, ok=1)
        cases.append({"arm": arm, "hit": hit, "wall_count": c["end"],
                      "profile_count": int(profile["window"])})
    take("END", mode=mode, cases=len(ARMS), errors=0, restored=1)
    require(next(rows, None) is None, "extra records")
    return {"mode": mode, "rows": 9+6*len(ARMS), "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--mode", choices=("fallback", "image_c"), default="fallback")
    args = parser.parse_args()
    with args.log.open(errors="replace") as inp:
        print(json.dumps(validate(inp, args.mode), indent=2))


if __name__ == "__main__":
    main()
