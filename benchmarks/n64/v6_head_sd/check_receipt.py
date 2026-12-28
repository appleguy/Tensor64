"""Check the V6HD timing and ownership receipt. Fallback has zero SD activity."""
import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median

DONOR = Path(__file__).resolve().parents[1] / "v6_head_signed_stream" / "check_receipt.py"
spec = importlib.util.spec_from_file_location("head_stream_receipt", DONOR)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

number = reference.number
delta = reference.delta
BAND_STAMPS = (
    "issue_start", "len_end", "issue_end", "join_start", "join_end", "work_start",
    "prime_end", "tail_start", "sp_end", "work_end", "select_end",
)
SD_STAMPS = ("stage_lo", "stage_hi", "post_lo", "post_hi", "first_lo", "first_hi",
             "head_lo", "head_hi")


def check_sd(row, mode, arm, start, end):
    jobs = 8 if arm == "s" else 0
    assert (number(row,"jobs"),number(row,"sd_bad"),number(row,"sd_guard"),row["ok"]) == (jobs,0,0,"1")
    stamps = {k:number(row,k) for k in SD_STAMPS}
    polls, first, head = (number(row,k) for k in ("polls","first","head"))
    if mode == "fallback":
        assert not (polls or first or head or any(stamps.values()))
        return {}
    assert polls > 0
    assert all((x >> 31) == 1 and not x & (1<<30) and x & 63 == jobs for x in (first,head))
    seen_first = (first >> 16) & 63
    assert seen_first <= jobs and (head >> 16) & 63 == jobs and not head & (1<<15)
    if polls == 1:
        assert seen_first == jobs and first == head
        assert stamps["first_lo"] == stamps["head_lo"] and stamps["first_hi"] == stamps["head_hi"]
    else:
        assert seen_first < jobs
    observations = ("first_lo","first_hi") + (("head_lo","head_hi") if polls > 1 else ())
    chronological = [stamps[k] for k in SD_STAMPS[:4]] + [start,end] + [stamps[k] for k in observations]
    offsets = [delta(chronological[0],v) for v in chronological]
    assert offsets == sorted(offsets) and offsets[-1] < 0x80000000
    return {
        "stage_count": delta(stamps["stage_lo"],stamps["stage_hi"]),
        "post_count": delta(stamps["post_lo"],stamps["post_hi"]),
        "first_head": seen_first, "polls": polls,
        "first_after_wall_count": delta(end,stamps["first_hi"]),
        "full_after_wall_count": delta(end,stamps["head_hi"]),
        "post_to_full_count": delta(stamps["post_hi"],stamps["head_hi"]),
        "censored_first_full": polls == 1,
    }


def decode(lines, mode):
    rows = iter((f[1],dict(x.split("=",1) for x in f[2:]))
                for line in lines if line.startswith("V6HD,")
                for f in [line.strip().split(",")])

    def take(expected):
        tag,row = next(rows)
        assert tag == expected,(tag,expected)
        return row

    image = take("IMAGE")
    assert image["mode"] == mode and image["ok"] == "1"
    arms = "csscsccs" if mode == "image_c" else "cc"
    assert take("BOOT") == dict(build="v6hsd28",memory="8388608",schema="1",cases=str(len(arms)))
    assert take("PLAN") == dict(impl="p",arms=arms,rows="104",bands="16",bytes="1048320",
                                jobs="8",sectors="111",sd_bytes="454656")
    init = number(take("INIT"),"claim")
    assert init > 0
    if mode == "image_c":
        ext = take("EXTENT")
        assert [number(ext,k) for k in ("file_sector","lba","sectors","cart","ok")] == [4896,6888736,2048,0x02000000,1]
    cases = []
    for i,arm in enumerate(arms):
        window = take("PROFILE")
        reference.profile(window,"case",i,mode)
        case = take("CASE")
        assert (number(case,"id"),case["arm"],case["impl"]) == (i,arm,"p")
        assert [number(case,k) for k in ("rows","bands","bytes","cmds")] == [1664,16,1048320,16]
        start,end = [number(case,k) for k in ("start","end")]
        clocks = {k:number(case,k) for k in (*reference.CLOCKS,"setup","imem")}
        assert 0 < clocks["imem"] <= clocks["setup"]
        assert clocks["total"] == delta(start,end) <= number(window,"window")
        assert clocks["prime"] + clocks["drain"] <= clocks["work"]
        clocks["remainder"] = clocks["total"]-sum(clocks[k] for k in ("prep","pi_open","pi_join","work","select"))
        assert clocks["remainder"] >= 0
        details = {}
        for b in (0,1,15):
            row = take("BAND")
            reference.address(row,"b",b)
            assert (number(row,"id"),number(row,"b")) == (i,b)
            time = {k:delta(start,number(row,k)) for k in BAND_STAMPS}
            assert list(time.values()) == sorted(time.values()) and time["select_end"] <= clocks["total"]
            assert number(row,"issue_status") & 7 == 0 and number(row,"join_status") & 4 == 0
            details[b] = time | {"join_status":number(row,"join_status")}
        assert details[0]["join_end"] <= details[1]["issue_start"]
        assert details[1]["issue_end"] <= details[0]["work_start"]
        assert details[0]["select_end"] <= details[1]["join_start"]
        sd = take("SD")
        assert number(sd,"id") == i
        observed = check_sd(sd,mode,arm,start,end)
        check = take("CHECK")
        assert number(check,"id") == i and check["ok"] == "1"
        assert all(number(check,k) == 0 for k in reference.ZERO)
        assert [number(check,k) for k in ("argmax","logit_bits")] == [827,0x4297b2f6]
        cases.append(dict(arm=arm,**clocks,bands=details,sd=observed))
    for b in range(16):
        reference.profile(take("PROFILE"),"transport",b,mode)
        row = take("TRANSPORT")
        reference.address(row,"b",b)
        assert row["arm"] == "b" and [number(row,k) for k in ("id","b","bad")] == [b,b,0]
        assert 0 < number(row,"alias_changed") <= 312
    assert take("END") == dict(mode=mode,cases=str(len(arms)),errors="0",restored="1")
    assert next(rows,None) is None
    result = {"mode":mode,"claim":init,"cases":cases,"transport":16}
    if mode == "image_c":
        pairs = [sorted(cases[i:i+2],key=lambda r:r["arm"]) for i in range(0,len(arms),2)]
        diffs = {k:[s[k]-c[k] for c,s in pairs] for k in (*reference.CLOCKS,"remainder")}
        result |= {"s_minus_c":diffs,"median_s_minus_c":{k:median(v) for k,v in diffs.items()}}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--mode",default="fallback",choices=("image_c","fallback"))
    args = cli.parse_args()
    print(json.dumps(decode(args.receipt.read_text().splitlines(),args.mode),indent=2))
