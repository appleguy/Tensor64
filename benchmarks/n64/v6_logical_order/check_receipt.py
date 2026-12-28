"""Audit the logical-order guest's raw stamps and compare mirrored pairs."""
import argparse
import json
from pathlib import Path
from statistics import median

ARMS = "ollolool"
GROUPS = ("sc", "sw", "ac", "aw")


def number(row, key):
    return int(row[key], 0)


def decode(lines, mode):
    rows = iter((parts[1], dict(field.split("=", 1) for field in parts[2:]))
                for line in lines if line.startswith("V6LO,")
                for parts in [line.rstrip().split(",")])

    def take(kind):
        tag, row = next(rows)
        assert tag == kind, (tag, kind)
        return row

    image = take("IMAGE")
    assert image["mode"] == mode and image["ok"] == "1"
    assert take("BOOT") == dict(build="v6logical1", memory="8388608", schema="1", cases="32")
    assert take("PLAN") == dict(rows="768", ranks="4", tiles="16", req="48", packet="26880",
                               depth="3320", down="420", identity="228", lookup="99",
                               arms=ARMS, modes="/".join(GROUPS))
    assert take("TRANSPORT") == dict(req="4", bytes="107520", bad="0", ok="1")
    groups = {}
    for group_idx, group in enumerate(GROUPS):
        cases = []
        for ordinal, arm in enumerate(ARMS):
            i = group_idx*len(ARMS)+ordinal
            profile, case, stamp, part, check = (
                take(k) for k in ("PROFILE", "CASE", "STAMP", "PART", "CHECK"))
            assert all(number(row,"id") == i for row in (profile, case, stamp, part, check))
            assert profile["mode"] == mode and profile["ok"] == "1"
            assert profile["restored"] == profile["boot"]
            if mode == "image_c":
                assert number(profile,"data") == 0xf0028
                assert [number(profile,k)>>16 for k in ("fast_on","fast_end","fast_off")] == [
                    0x5b06, 0x5b06, 0x5b00]
            else:
                assert profile["data"] == profile["boot"]
            assert (case["arm"],case["pi"]+case["cache"],case["depth"]) == (arm,group,"3320")
            assert number(case,"order") == (99 if arm == "l" else 228)
            start = number(stamp,"start")
            endpoints = [(number(stamp,k)-start)&0xffffffff for k in
                         ("lookup_end","exec_end","upkeep_end","combine_end","end")]
            lookup, exec_end, upkeep_end, combine_end, end = endpoints
            assert endpoints == sorted(endpoints)
            assert 0 < end == number(case,"total") <= number(profile,"window")
            assert number(part,"req") == 48 and number(part,"bytes") == 48*26880
            busy, dispatch, issue, join = (number(part,k) for k in ("wire_busy","dispatch","issue","join"))
            assert 0 <= busy <= 48
            assert all(number(check,k) == 0 for k in ("raw_bad","plane_bad","out_bad","guard_bad","pi_bad"))
            assert check["ok"] == "1"
            work = exec_end-lookup-dispatch-issue-join
            assert work > 0
            cases.append(dict(id=i, arm=arm, total=end, lookup=lookup, dispatch=dispatch,
                              issue=issue, join=join, wire_busy=busy,
                              exec_other=work, upkeep=upkeep_end-exec_end,
                              combine=combine_end-upkeep_end, end_tail=end-combine_end,
                              excluding_join=end-join, excluding_pi=end-issue-join))
        pairs = []
        for first, second in zip(cases[::2], cases[1::2]):
            original, lookup = sorted((first,second), key=lambda row: row["arm"], reverse=True)
            assert (original["arm"],lookup["arm"]) == ("o","l")
            pairs.append({k: lookup[k]-original[k] for k in lookup if k not in ("id","arm")})
        groups[group] = dict(cases=cases, pairs_l_minus_o=pairs,
                             median_delta={k:median(row[k] for row in pairs) for k in pairs[0]})
    assert take("END") == dict(mode=mode,cases="32",errors="0",restored="1")
    assert next(rows,None) is None
    return dict(mode=mode, groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--mode",default="fallback",choices=("fallback","image_c"))
    args = parser.parse_args()
    print(json.dumps(decode(args.receipt.read_text().splitlines(),args.mode),indent=2))
