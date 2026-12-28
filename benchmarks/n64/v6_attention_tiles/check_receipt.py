"""Validate V6KT receipt semantics and form adjacent matched Count deltas."""
import argparse
import json
from pathlib import Path
from statistics import median

LIVES = (4,8,16,32,64,65,96,127,128)
DIAG = (64,65,128)
MODES = {"reader":"fttftfft","bridge":"iffi","diag":"ift"}
CLOCKS = ("append","wall","sum","whole")
BAD = ("kv_bad","out_bad")


def counts(raw, mode):
    row = {name:int(value) for name,value in raw.items()}
    assert all(row[k] == 0 for k in BAD)
    first = row["append_start"]
    times = [(row[k]-first)&0xffffffff for k in ("append_end","start","end")]
    assert times == sorted(times)
    assert row["append"] == times[0] > 0
    assert row["wall"] == times[2]-times[1] > 0
    stages = row["qk"]+row["soft"]+row["av"]
    if mode == "diag":
        assert row["groups"] == 4 and 0 < stages <= row["wall"]
    else:
        assert row["groups"] == 0 and stages == 0
    return dict(row,sum=row["append"]+row["wall"],whole=times[2])


def pairs(rows, control, candidate):
    matched = [{r["arm"]:r for r in rows[i:i+2]} for i in range(0,len(rows),2)]
    gains = {k:[p[control][k]-p[candidate][k] for p in matched] for k in CLOCKS}
    return dict(control=control,candidate=candidate,control_minus_candidate=gains,
                paired_median={k:median(v) for k,v in gains.items()},
                medians={arm:{k:median(r[k] for r in rows if r["arm"] == arm) for k in CLOCKS}
                         for arm in (control,candidate)})


def decode(lines):
    records = iter((fields[1],dict(w.split("=",1) for w in fields[2:]))
                   for line in lines if line.startswith("V6KT,")
                   for fields in [line.strip().split(",")])

    def take(tag):
        actual,row = next(records)
        assert actual == tag, (actual,tag)
        return row

    assert take("BOOT") == dict(build="v6kt28",schema="1",ctx="128",heads="12",kv="4",
                                dim="64",count_hz="46875000",cases="117")
    assert take("PLAN") == dict(lives="/".join(map(str,LIVES)),reader=MODES["reader"],
                                bridge=MODES["bridge"],diag="/".join(map(str,DIAG)))
    points = {}
    for live in LIVES:
        cal = {k:int(v) for k,v in take("CAL").items()}
        assert cal["live"] == live
        assert 0 <= cal["pre_min"] <= cal["pre_max"] and 0 <= cal["post_min"] <= cal["post_max"]
        modes = {}
        for mode,arms in MODES.items():
            if mode == "diag" and live not in DIAG:
                continue
            rows = []
            for rep,arm in enumerate(arms):
                row = take("TIME")
                assert row.pop("mode") == mode and row.pop("arm") == arm
                row = counts(row,mode)
                assert (row["live"],row["rep"]) == (live,rep)
                rows.append(dict(arm=arm,**row))
            modes[mode] = dict(samples=rows)
            if mode in ("reader","bridge"):
                modes[mode].update(pairs(rows,arms[0],arms[1]))
        points[live] = dict(cal=cal,**modes)
    assert take("END") == dict(cases="117",errors="0")
    assert next(records,None) is None
    return dict(samples=117,points=points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    path = parser.parse_args().receipt
    print(json.dumps(decode(path.read_text().splitlines()),indent=2))
