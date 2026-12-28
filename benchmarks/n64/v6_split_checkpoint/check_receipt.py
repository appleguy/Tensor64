"""Check raw V6CP chronology and price the matched elapsed intervals."""
import argparse
import json
from pathlib import Path
from statistics import median

ARMS = "scsccscsscuu"


def decode(lines, mode):
    rows = iter((fields[1], dict(item.split("=", 1) for item in fields[2:]))
                for line in lines if line.startswith("V6CP,")
                for fields in [line.rstrip().split(",")])

    def take(tag):
        actual, row = next(rows)
        assert actual == tag, (actual, tag)
        return row

    def number(row, key):
        return int(row[key], 0)

    image = take("IMAGE")
    assert image["mode"] == mode and image["ok"] == "1"
    assert take("BOOT") == dict(build="v6splitcp1", memory="8388608", schema="1", cases="12")
    assert take("PLAN") == dict(
        arms=ARMS, rows="64", cols="512", tiles="16", cut="32", high="14336", low="12544",
        cart_high="0x100a0000", cart_low="0x1009cf00", dram="0x00600040")
    prep = take("PREP")
    assert all(number(prep, key) > 0 for key in ("repack_act", "imem"))

    cases = []
    for i, arm in enumerate(ARMS):
        profile, case, stamp, pi, check = (take(k) for k in ("PROFILE", "CASE", "STAMP", "PI", "CHECK"))
        assert all(number(row, "id") == i for row in (profile, case, stamp, pi, check))
        assert profile["mode"] == mode and profile["ok"] == "1" and profile["restored"] == profile["boot"]
        if mode == "image_c":
            assert number(profile, "data") == 0xf0028
            assert [number(profile, k)>>16 for k in ("fast_on", "fast_end", "fast_off")] == [
                0x5b06, 0x5b06, 0x5b00]
        else:
            assert profile["data"] == profile["boot"]
        assert case["arm"] == arm and number(case, "warm") == (i >= 2)
        origin = number(stamp, "start")

        def at(row, key):
            return (number(row, key)-origin) & 0xffffffff

        high_issue, high_len, high_join, low_issue, low_len, low_join = (
            at(pi, k) for k in ("high_issue", "high_len", "high_join", "low_issue", "low_len", "low_join"))
        work_start, work_end, end = (at(stamp, k) for k in ("work_start", "work_end", "end"))
        assert 0 < high_issue <= high_len <= work_start < work_end < end == number(case, "total")
        assert high_len <= high_join <= low_issue <= low_len < low_join <= end <= number(profile, "window")
        assert tuple(number(pi, k) for k in ("high_wr", "low_wr", "ack_mid", "ack_end")) == (
            14335, 12543, 642816, 669696)
        assert all(number(pi, key)&4 == 0 for key in ("probe", "terminal"))
        hit = arm == "c" and (number(pi, "probe")&3) == 0
        assert number(case, "hit") == hit
        seam_cost = 0
        if arm == "u":
            assert number(stamp, "seam") == number(stamp, "resume") == 0
        else:
            seam, resume = (at(stamp, k) for k in ("seam", "resume"))
            assert work_start < seam <= resume < work_end
            seam_cost = resume-seam
        if arm == "c":
            probe_lo, probe_hi = (at(stamp, k) for k in ("probe_lo", "probe_hi"))
            assert seam <= probe_lo < probe_hi <= resume
            if hit:
                assert probe_hi <= high_join <= low_len <= resume
            else:
                assert resume < work_end <= high_join
        else:
            assert number(stamp, "probe_lo") == number(stamp, "probe_hi") == number(pi, "probe") == 0
        if not hit:
            assert work_end <= high_join
        assert check["ok"] == "1" and all(number(check, k) == 0 for k in (
            "raw_bad", "logit_bad", "guard_bad", "dmem_bad", "input_bad", "pi_bad"))
        cases.append(dict(id=i, arm=arm, hit=hit, total=end, work=work_end-work_start-seam_cost,
                          seam=seam_cost, terminal=end-work_end, high_open=high_len-high_issue,
                          low_open=low_len-low_issue))
    assert take("END") == dict(mode=mode, cases="12", errors="0", restored="1")
    assert next(rows, None) is None
    pairs = []
    for a, b in zip(cases[2:10:2], cases[3:10:2]):
        control, candidate = sorted((a, b), key=lambda case: case["arm"], reverse=True)
        assert (control["arm"], candidate["arm"]) == ("s", "c")
        pairs.append({key: candidate[key]-control[key] for key in ("total", "work", "seam", "terminal")})
    seam_cost = (median(c["work"] for c in cases[2:10] if c["arm"] == "s")
                 - median(c["work"] for c in cases[10:12]))
    return dict(mode=mode, cases=cases, pairs_c_minus_s=pairs, seam_work_s_minus_u=seam_cost,
                hits=sum(c["hit"] for c in cases), restored=len(cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--mode", default="fallback", choices=("fallback", "image_c"))
    args = parser.parse_args()
    print(json.dumps(decode(args.receipt.read_text().splitlines(), args.mode), indent=2))
