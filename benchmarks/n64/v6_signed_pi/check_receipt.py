"""Check the V6X offline receipt and raw Count accounting."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

GROUPS = (
    ("dn6", "signed", 16, 26880, 64),
    ("head6", "signed", 16, 65520, 104),
    ("head6", "fixedpos", 8, 65520, 104),
    ("head6", "legacypos", 8, 65520, 104),
)


def check(lines, mode):
    entries = defaultdict(list)
    terminal = []
    for line in lines:
        match = re.fullmatch(r"V6X,([A-Z]+),(.+)", line.strip())
        if match is None:
            continue
        tag, raw = match.groups()
        fields = dict(field.split("=", 1) for field in raw.split(","))
        assert tag != "FAIL", fields
        if tag == "END":
            terminal.append(fields)
        if tag in ("PROFILE", "CASE", "STAMP", "PI", "CHECK"):
            entries[int(fields["id"])].append((tag, fields))

    assert terminal == [dict(mode=mode, cases="48", errors="0", restored="1")]
    assert list(entries) == list(range(48))
    index = 0
    totals = Counter()
    for shape, scale, count, size, rows in GROUPS:
        for local in range(count):
            lines = entries[index]
            assert [tag for tag, _ in lines] == ["PROFILE", "CASE", "STAMP", "PI", "CHECK"]
            prof, case, stamp, pi, oracle = [fields for _, fields in lines]
            bank = ("ssddddssddssssdd" if count == 16 else "dddddddd")[local]
            arm = ("iaaiiaaiaiiaaiia" if count == 16 else "iaaiaiia")[local]
            assert (case["shape"], case["scale"], case["bank"], case["arm"]) == (shape, scale, bank, arm)
            assert int(case["warm"]) == (local != 0)
            assert prof["mode"] == mode and prof["ok"] == "1" and prof["boot"] == prof["restored"]
            if mode == "fallback":
                assert prof["data"] == prof["boot"]
            else:
                assert int(prof["data"], 0) == 0xF0028
                for name, bits in (("fast_on", 0x5B06), ("fast_end", 0x5B06), ("fast_off", 0x5B00)):
                    assert int(prof[name], 0) >> 16 == bits

            start = int(stamp["start"])
            keys = ("start", "work_start", "prime_end", "tail_start", "sp_end", "work_end", "end")
            offsets = [(int(stamp[k])-start) & 0xFFFFFFFF for k in keys]
            assert offsets == sorted(offsets)
            _, work_start, _, _, _, work_end, end = offsets
            assert [int(case[k]) for k in ("issue", "work", "tail", "total")] == [
                work_start, work_end-work_start, end-work_end, end,
            ]
            assert 0 < end <= int(prof["window"])
            assert all(int(pi[k], 0) & 4 == 0 for k in ("first", "last", "final"))
            assert int(pi["final"], 0) & 3 == 0
            if arm == "a":
                assert int(case["bytes"]) == size and int(pi["wr_len"]) == size-1
                assert 0 <= int(pi["len"]) <= int(pi["len_end"]) <= work_start
                assert 0 < int(pi["idle_hi"]) <= end
                if int(pi["busy"]):
                    assert int(pi["len"]) <= int(pi["busy_lo"]) <= int(pi["idle_hi"])
                totals["active_cases"] += 1
                totals["pi_verified_bytes"] += size
            else:
                assert all(pi[k] == "0" for k in ("wr_len", "len", "len_end", "busy", "busy_lo", "idle_hi"))
                assert case["bytes"] == "0"
            assert oracle["ok"] == "1"
            assert all(value == "0" for name, value in oracle.items() if name.endswith("_bad"))
            slabs = 2 if shape == "dn6" else 3
            assert int(oracle["logits"]) == rows and int(oracle["raw"]) == rows*slabs
            totals["logits_checked"] += rows
            totals["integer_lanes_checked"] += rows*3
            totals["profile_restores"] += 1
            index += 1
    return {"cases": index, "mode": mode, **totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--mode", choices=("fallback", "image_c"), default="fallback")
    args = parser.parse_args()
    print(json.dumps(check(args.receipt.read_text().splitlines(), args.mode), sort_keys=True))
