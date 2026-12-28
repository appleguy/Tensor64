"""Compare single-LEN seam reissue against split and non-crossing controls.

Every comparison stays within one pass and shape. A split has a real
inter-request gap, which belongs to the host schedule, not the wire.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean, median

from .sc64_joint_service import HZ, add, bounds, rate, span, summary


def envelope(case):
    p = case["parts"]
    arm = case["arm"]
    size = arm["bytes"]
    if (not case["check"]["ok"] or sum(x["bytes"] for x in p) != size
            or len(p) != 1+(arm["arm"]=="split")):
        raise ValueError("wrong data or PI partition")
    elapsed = p[-1]["join_hi"]-p[0]["launch_lo"]
    service = add([x["service"] for x in p])
    live = all(x["status"] & 1 for x in p)
    if not live or not 0 < service[0] <= service[1] <= elapsed+len(p):
        raise ValueError("no two-sided PI duration bracket")
    gap = span(p[1]["start"],p[0]["finish"]) if len(p)==2 else [0,0]
    return dict(id=arm["id"],address=arm["cart"],bytes=size,service=service,
                gap=gap,elapsed=elapsed,MB_s=bounds(size,service),
                issue_to_join_MB_s=rate(size,elapsed))


def pair(a,b):
    diff = span(a["service"],b["service"])
    return dict(wire=diff,center=mean(diff),elapsed=a["elapsed"]-b["elapsed"])


def aggregate(rows):
    n = len(rows)
    out = {}
    for arm in ("plain","cross","split"):
        samples = [r[arm] for r in rows]
        size = sum(r["bytes"] for r in samples)
        total = add([r["service"] for r in samples])
        out[arm] = dict(count=total,MB_s=bounds(size,total),
                        middle_MB_s=rate(size,mean(total)),
                        wall_MB_s=rate(size,sum(r["elapsed"] for r in samples)))
    for key in ("cross_minus_plain","split_minus_cross"):
        pairs = [r[key] for r in rows]
        fences = [p["wire"] for p in pairs]
        out[key] = dict(wire=summary(p["center"] for p in pairs),
                        mean_interval=[x/n for x in add(fences)],
                        median_interval=[median(x[i] for x in fences) for i in (0,1)],
                        wall=summary(p["elapsed"] for p in pairs),
                        positive_wall=sum(p["elapsed"]>0 for p in pairs),
                        positive_wire=sum(a>0 for a,b in fences),
                        negative_wire=sum(b<0 for a,b in fences))
    out["split_gap"] = summary(mean(r["split"]["gap"]) for r in rows)
    return out


def compare(receipt):
    if (receipt["mode"]!="image_c" or not receipt["timing_usable"] or
            not receipt["crossing_verified"] or receipt["failed_crossings"] or
            receipt["skipped"] or len(receipt["cases"])!=108):
        raise ValueError("requires verified physical 108-case CROSS receipt")
    table = {}
    for c in receipt["cases"]:
        a = c["arm"]
        table[a["pass"],a["shape"],a["arm"]] = c
    rows = []
    for s in range(9):
        for j in range(4):
            arms = {k:table[j,s,k] for k in ("plain","cross","split")}
            a = arms["cross"]["arm"]
            r = {k:envelope(c) for k,c in arms.items()}
            if (r["cross"]["address"]!=r["split"]["address"] or
                    r["cross"]["address"]-r["plain"]["address"]!=65536 or
                    len({c["bytes"] for c in r.values()})!=1 or
                    a["cart"]+a["left"]!=a["seam"]):
                raise ValueError("unmatched control")
            rows.append(dict(shape=s,run=j,width=a["bytes"],left=a["left"],seam=a["seam"],
                             **r,cross_minus_plain=pair(r["cross"],r["plain"]),
                             split_minus_cross=pair(r["split"],r["cross"])))
    grouped = {}
    for s in range(9):
        group = [r for r in rows if r["shape"]==s]
        width, left = group[0]["width"], group[0]["left"]
        if {(r["width"],r["left"]) for r in group}!={(width,left)}:
            raise ValueError("geometry changed across passes")
        grouped[f"{width}/{left}"] = aggregate(group)
    if len(grouped)!=9:
        raise ValueError("missing shapes")
    all_rows = aggregate(rows)
    extra = all_rows["cross_minus_plain"]
    saved = all_rows["split_minus_cross"]
    metrics = dict(cases=108,transfers=sum(len(c["parts"]) for c in receipt["cases"]),
                   checked_words=sum(c["check"]["words"] for c in receipt["cases"]),
                   single_cross_bytes=sum(r["width"] for r in rows),
                   plain_MB_s=all_rows["plain"]["middle_MB_s"],
                   crossing_MB_s=all_rows["cross"]["middle_MB_s"],
                   two_part_MB_s=all_rows["split"]["middle_MB_s"],
                   crossing_extra_count=extra["wire"]["median"],
                   crossing_extra_low_count=extra["median_interval"][0],
                   crossing_extra_high_count=extra["median_interval"][1],
                   crossing_elapsed_count=extra["wall"]["median"],
                   split_extra_count=saved["wire"]["median"],
                   split_extra_elapsed_count=saved["wall"]["median"],
                   split_extra_elapsed_us=saved["wall"]["median"]*1e6/HZ,
                   split_slower=saved["positive_wall"])
    for key,t in grouped.items():
        metrics["extra_" + key.replace("/","_")] = t["cross_minus_plain"]["wire"]["median"]
    score = dict(units="Count, decimal MB/s. Wire brackets include status sampling uncertainty.",
                 limit="Single PI, no SD or simultaneous kernel. Split and cross sources coincide. "
                       "Plain source differs by 64 KiB. Elapsed includes host overhead.",
                 pooled=all_rows,shapes=grouped,rows=rows,view=receipt["view"],
                 seams={str(seam):aggregate([r for r in rows if r["seam"]==seam])
                        for seam in sorted({r["seam"] for r in rows})})
    return score,metrics


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("physical",type=Path)
    root = parser.parse_args().physical
    result,metrics = compare(json.loads((root/"comparison.json").read_bytes()))
    for filename,obj in (("score.json",result),("tracking-metrics.json",metrics)):
        (root/filename).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics))


if __name__=="__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22
