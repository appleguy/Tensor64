"""Verify V6R receipts, preserving Count and separating preparation and PI tail."""
import argparse
import json
from pathlib import Path
from statistics import median


def number(fields, key):
    return int(fields[key], 0)


def check(lines, mode):
    rows = []
    for line in lines:
        if not line.startswith("V6R,"):
            continue
        _, tag, *fields = line.strip().split(",")
        assert tag != "FAIL", line
        rows.append((tag, dict(field.split("=", 1) for field in fields)))
    case_rows = ["PROFILE", "CASE", "STAMP", "PI", "CHECK"]
    assert [tag for tag, _ in rows] == (
        ["IMAGE", "BOOT", "PLAN"] + (["PREP"] + case_rows*8)*2 + ["END"]
    )
    arm_sequence = "iaaiaiia"
    image, boot, plan = [fields for _, fields in rows[:3]]
    assert image["mode"] == mode and image["ok"] == "1"
    assert boot == dict(build="v6vrsp28", memory="8388608", schema="1", cases="16")
    assert plan == dict(arms=arm_sequence, rows="64", cols="768", groups="24", strips="3",
                        bytes="52224", cart="0x10081000", dram="0x00600040")
    assert rows[-1][1] == dict(mode=mode, cases="16", errors="0", restored="1")
    result = {"mode": mode, "cases": 16, "dots": 24576, "logits": 1024,
              "verified_pi_bytes": 8*52224, "active_busy_after_work": 0, "fixtures": {}}
    for f, fixture in enumerate(("regular", "edge")):
        base = 3+f*(1+8*len(case_rows))
        prep = rows[base][1]
        assert prep["fixture"] == fixture
        assert 0 < number(prep, "code_bytes") <= 4096 and number(prep, "code_bytes") % 8 == 0
        times = {arm: [] for arm in "ia"}
        for j, arm in enumerate(arm_sequence):
            start_row = base+1+j*len(case_rows)
            profile, case, stamp, pi, oracle = [
                fields for _, fields in rows[start_row:start_row+len(case_rows)]
            ]
            assert {x["id"] for x in (profile, case, stamp, pi, oracle)} == {str(f*8+j)}
            assert (case["fixture"], case["arm"], int(case["first"])) == (fixture, arm, j == 0)
            assert profile["mode"] == mode and profile["ok"] == "1"
            assert profile["boot"] == profile["restored"]
            if mode == "fallback":
                assert profile["data"] == profile["boot"]
            else:
                assert number(profile, "data") == 0xF0028
                for key, top in (("fast_on", 0x5B06), ("fast_end", 0x5B06), ("fast_off", 0x5B00)):
                    assert number(profile, key) >> 16 == top
            zero = number(stamp, "start")
            a, b, z = ((number(stamp, k)-zero) & 0xFFFFFFFF for k in ("work_start", "work_end", "end"))
            assert 0 <= a <= b <= z <= number(profile, "window")
            assert [number(case, k) for k in ("issue", "work", "tail", "total")] == [a, b-a, z-b, z]
            assert all(number(pi, k)&4 == 0 for k in ("first", "last", "final"))
            assert number(pi, "final")&3 == 0
            if arm == "a":
                assert case["bytes"] == "52224" and pi["wr_len"] == "52223"
                assert 0 <= number(pi, "len") <= number(pi, "len_end") <= a
                assert 0 < number(pi, "idle_hi") <= z
                if number(pi, "busy"):
                    assert number(pi, "len") <= number(pi, "busy_lo") <= number(pi, "idle_hi")
                result["active_busy_after_work"] += bool(number(pi, "last") & 3)
            else:
                assert case["bytes"] == "0" and all(number(pi, k) == 0 for k in (
                    "wr_len", "len", "len_end", "busy", "busy_lo", "idle_hi"
                ))
            assert (oracle["dots"], oracle["logits"], oracle["ok"]) == ("1536", "64", "1")
            assert all(v == "0" for k, v in oracle.items() if k.endswith("_bad"))
            times[arm].append(case)
        result["fixtures"][fixture] = {
            "act_count": number(prep, "act"), "setup_count": number(prep, "setup"),
            "code_bytes": number(prep, "code_bytes"),
            **{arm: {k: median(number(c, k) for c in cases) for k in ("work", "tail", "total")}
               for arm, cases in times.items()},
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--mode", choices=("fallback", "image_c"), default="fallback")
    args = parser.parse_args()
    print(json.dumps(check(args.receipt.read_text().splitlines(), args.mode), indent=2, sort_keys=True))
