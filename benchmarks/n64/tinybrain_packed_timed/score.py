"""Physical .388 kernel costs and serialized versus joint wall, in Count."""
import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .check_receipt import validate
    from .overlap_receipt import validate as joint
else:
    from check_receipt import validate
    from overlap_receipt import validate as joint

HZ = 46_875_000
NAMES = ("gate_up", "value_a12_0", "value_a12_1", "down_q4", "down_half",
         "down_fixed", "value_a8_0", "value_a8_1", "head128_half", "head128_fixed",
         "head104_fixed", "tail72_half", "strip104_fixed", "strip72_half",
         "head104_half", "strip104_half", "tail72_fixed", "strip72_fixed")


def project(lines):
    cases = validate(lines)["cases"]
    m = {}
    for name, r in zip(NAMES, cases, strict=True):
        for key in ("prep", "t0", "hot", "hot_min", "hot_max"):
            m[name+"_"+key] = r[key]
    for fmt in ("fixed", "half"):
        for kind in ("wide", "tile", "strip"):
            if kind == "wide":
                ticks = 250*m[f"head128_{fmt}_hot"]
            else:
                a, b = ("head", "tail") if kind == "tile" else ("strip", "strip")
                ticks = 307*m[f"{a}104_{fmt}_hot"] + m[f"{b}72_{fmt}_hot"]
            m[f"weighted_head_{fmt}_{kind}_s"] = ticks/HZ
        for kind in ("tile", "wide"):
            m[f"{fmt}_strip_minus_{kind}_s"] = (m[f"weighted_head_{fmt}_strip_s"] -
                                                m[f"weighted_head_{fmt}_{kind}_s"])
    return dict(metrics=m, hz=HZ, cases=cases,
                scope="First call listed separately, hot median of four further calls. "
                      "Weighted 32000 rows exclude preparation, transport and dispatch between calls.")


def overlap(lines):
    raw = joint(lines)
    pairs = raw["pairs"]
    rows = {}
    metrics = {}
    for r in pairs:
        r["issue"] = r["posted"]
        r["join"] = r["joined"]-r["idle"]
        r["tail"] = max(0, r["idle"]-r["hi"])
        r["exposed_to_idle"] = r["idle"]-(r["work"] if r["overlap"] else 0)
        r["other"] = r["end"]-r["work"]-r["exposed_to_idle"]-r["join"]
        if r["other"] < 0:
            raise ValueError("overlapping accounting")
    keys = ("end", "work", "issue", "lower", "upper", "tail", "exposed_to_idle", "join", "other")
    for i, name in enumerate(NAMES):
        c0, o1, o2, c3 = pairs[i*4:i*4+4]
        a = {k: median([c0[k], c3[k]]) for k in keys}
        b = {k: median([o1[k], o2[k]]) for k in keys}
        delta = {k: b[k]-a[k] for k in keys}
        rows[name] = dict(serial=a, simultaneous=b, delta=delta,
                          matched=[o1["end"]-c0["end"], o2["end"]-c3["end"]])
        for k in ("work", "lower", "upper", "end"):
            metrics[name+"_"+k+"_delta"] = delta[k]
        metrics[name+"_serial"] = a["end"]
        metrics[name+"_joint"] = b["end"]
    metrics["wins"] = sum(d < 0 for v in rows.values() for d in v["matched"])
    metrics["busy_after_work"] = sum(p["post_work_busy"] for p in pairs)
    metrics["median_pair_wall_delta"] = median(d for v in rows.values() for d in v["matched"])
    metrics["median_pair_work_delta"] = median(pairs[i+j]["work"]-pairs[i+k]["work"]
                                               for i in range(0, len(pairs), 4)
                                               for j, k in ((1, 0), (2, 3)))
    return dict(hz=HZ, metrics=metrics, rows=rows, raw=raw,
                scope="Same-size independent next read. Serial, joint, joint, serial. "
                      "Time through first idle includes issue and polling. Work includes RSP, "
                      "SP DMA and CPU fold. No internal bus occupancy, SD or token wall.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--overlap", action="store_true")
    args = p.parse_args()
    print(json.dumps((overlap if args.overlap else project)(args.receipt.read_text()), indent=2))
