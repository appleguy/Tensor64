"""Validate V6KA receipts and compute matched Count deltas."""
import argparse
import json
from pathlib import Path
from statistics import median

LIVES = (4,8,16,32,64,65,96,127,128)
DIAG = (64,65,128)
MODES = {"main":"hffhfhhf","unroll":"huuh","diag":"hfu"}
KEYS = ("append","wall","net","whole")


def delta(lo, hi):
    return (hi-lo)&0xffffffff


def decode(lines):
    records = iter((f[1],dict(w.split("=",1) for w in f[2:]))
                   for line in lines if line.startswith("V6KA,")
                   for f in [line.strip().split(",")])

    def take(tag):
        actual,values = next(records)
        assert actual == tag, (actual,tag)
        return values

    assert take("BOOT") == dict(build="v6ka28",schema="1",ctx="128",heads="12",kv="4",
                                dim="64",count_hz="46875000",cases="117")
    assert take("PLAN") == dict(lives="/".join(map(str,LIVES)),main=MODES["main"],
                                unroll=MODES["unroll"],diag="/".join(map(str,DIAG)))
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
                counts = {k:int(v) for k,v in row.items()}
                assert (counts["live"],counts["rep"],counts["kv_bad"],counts["out_bad"]) == (live,rep,0,0)
                start = counts["append_start"]
                stamps = [delta(start,counts[k]) for k in ("append_end","start","end")]
                assert stamps == sorted(stamps)
                assert counts["append"] == stamps[0] > 0
                assert counts["wall"] == stamps[2]-stamps[1] > 0
                stages = counts["qk"]+counts["soft"]+counts["av"]
                if mode == "diag":
                    assert counts["groups"] == 4 and 0 < stages <= counts["wall"]
                else:
                    assert counts["groups"] == 0 and stages == 0
                rows.append(dict(arm=arm,**counts,net=counts["append"]+counts["wall"],whole=stamps[2]))
            data = dict(samples=rows)
            if mode != "diag":
                comparison = arms[1]
                pairs = [sorted(rows[i:i+2],key=lambda c:c["arm"] != "h")
                         for i in range(0,len(rows),2)]
                gains = {k:[h[k]-candidate[k] for h,candidate in pairs] for k in KEYS}
                data.update(control_minus_candidate=gains,
                    medians={arm:{k:median(r[k] for r in rows if r["arm"] == arm) for k in KEYS}
                             for arm in ("h",comparison)},
                    paired_median={k:median(v) for k,v in gains.items()})
            modes[mode] = data
        points[live] = dict(cal=cal,**modes)
    assert take("END") == dict(cases="117",errors="0")
    assert next(records,None) is None
    return dict(samples=117,points=points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    path = parser.parse_args().receipt
    print(json.dumps(decode(path.read_text().splitlines()),indent=2))
