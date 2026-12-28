"""Price matched PI bursts by RDRAM bank and VI scan phase.

Inputs are decoded placement captures. The two destination masks keep the same
cartridge source at each request ID. Match only within the same pass direction,
chunk size and phase. No attempt to align separate Count clocks is needed.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from .sc64_joint_service import MIB, MHZ, rate, span, summary


def poll_aliases(stamps, boot, n=256, stride=44):
    """Offsets verified from the two loads in the target busy loop."""
    return [i for i in range(n)
            if ((stamps + i * stride + 8) ^ boot) & 0x1ff0 == 0
            and (stamps + i * stride + 8) // 16 != boot // 16]


def scan(start, end, view, guard=0):
    """VI_CURRENT brackets include a little software on both sides of the DMA.

    A field wraps from 524 to 0 for the progressive mode tested. An observation
    in a boundary guard or a change of phase is kept separate. The longest DMA
    lasts much less than the 256 half-lines of active video.
    """
    first, last = view["v_start"] >> 16 & 1023, view["v_start"] & 1023
    field = view["v_sync"] + 1
    if not 0 <= start < field or not 0 <= end < field or (end-start) % field >= min(
            last-first, field-last+first):
        raise ValueError("unresolved scan interval")
    if first+guard <= start <= end < last-guard:
        return "active"
    if ((start <= end and (end < first-guard or start >= last+guard))
            or (start >= last+guard and end < first-guard)):
        return "blank"
    return "edge"


def inspect(case, direction, aliases, guard):
    view = case["view"]
    vi = view["origin"] // MIB
    if (view["origin"]+view["width"]*256-1)//MIB != vi:
        raise ValueError("frame spans banks")
    first = case["stamps"]["pre_line"]
    rows = []
    for p in case["pi"]:
        lo, hi = p["dram"], p["dram"] + p["bytes"]
        shared = max(0, min(hi, (vi+1)*MIB) - max(lo, vi*MIB))
        phase = scan(first, p["vi"], view, guard)
        where = "different" if not shared else "same" if shared == p["bytes"] else "partial"
        rows.append(dict(case=case["case"], direction=direction, id=p["id"],
                         phase=case["phase"], mask=case["mask"], bytes=p["bytes"],
                         cart=p["cart"], dram=lo, vi=[first, p["vi"]], scan=phase,
                         where=where, shared_bytes=shared, alias=p["id"] in aliases,
                         service=p["service"], mid=mean(p["service"]),
                         rate=rate(p["bytes"], mean(p["service"])),
                         final_bracket=p["idle_hi"]-p["busy_lo"],
                         gap=p["gap"], ack=p["join_hi"]-p["idle_hi"]))
        first = p["vi"]
    ticks = case["pi"][-1]["join_hi"] - case["pi"][0]["launch_lo"]
    return rows, dict(case=case["case"], count=ticks, rate=rate(case["check"]["pi_bytes"], ticks),
                      service_mid=sum(r["mid"] for r in rows),
                      gaps_mid=sum(mean(r["gap"]) for r in rows[1:]),
                      shared_bytes=sum(r["shared_bytes"] for r in rows))


def match(left, right):
    if left["cart"] != right["cart"] or left["id"] != right["id"] or (
            left["bytes"] != right["bytes"] or left["direction"] != right["direction"]
            or left["phase"] != right["phase"] or abs(left["dram"]-right["dram"]) != 2*MIB):
        raise ValueError("not a matched destination permutation")
    if not (left["shared_bytes"] or right["shared_bytes"]):
        return None
    near, far = (left, right) if left["shared_bytes"] else (right, left)
    if far["shared_bytes"]:
        raise ValueError("ambiguous paired bank")
    same_scan = near["scan"] == far["scan"]
    state = near["scan"] if same_scan else "mixed"
    kind = "alias" if near["alias"] else "partial" if near["where"] == "partial" else state
    delta = span(near["service"], far["service"])
    return dict(id=near["id"], phase=near["phase"], direction=near["direction"],
                cart=near["cart"], bytes=near["bytes"], shared_bytes=near["shared_bytes"],
                near=near["case"], far=far["case"], kind=kind, scan=[near["scan"],far["scan"]],
                delta=delta, mid=mean(delta), near_mid=near["mid"], far_mid=far["mid"])


def contrasts(pairs):
    out = {}
    for key in ("active", "blank", "edge", "mixed", "partial", "alias"):
        rows = [r for r in pairs if r["kind"] == key]
        if not rows:
            continue
        near, far = (sum(r[k] for r in rows) for k in ("near_mid", "far_mid"))
        size = sum(r["bytes"] for r in rows)
        out[key] = dict(n=len(rows), near_MBps=rate(size, near), far_MBps=rate(size, far),
                        pct_delta=100*(near/far-1), positive_min=sum(r["delta"][0]>0 for r in rows),
                        negative_max=sum(r["delta"][1]<0 for r in rows),
                        mean_delta=[mean(r["delta"][i] for r in rows) for i in (0,1)],
                        mid_delta=summary(r["mid"] for r in rows),
                        mean_us=(near-far)/len(rows)/MHZ)
    return out


def score(raw, stamps, boot, guard=0):
    if not raw.get("timing_usable") or len(raw["cases"]) != 16:
        raise ValueError("complete measured capture required")
    aliases = poll_aliases(stamps, boot)
    groups = defaultdict(dict)
    bursts, trains, pairs = [], [], []
    for num, case in enumerate(raw["cases"]):
        direction = "forward" if num < 8 else "reverse"
        rows, train = inspect(case, direction, aliases, guard)
        g = groups[(direction, case["chunk"], case["phase"])]
        if case["mask"] in g:
            raise ValueError("duplicate direction or mask")
        g[case["mask"]] = rows
        bursts.extend(rows)
        trains.append(train)
    for g in groups.values():
        for left, right in zip(g[0], g[2*MIB], strict=True):
            pair = match(left, right)
            if pair:
                pairs.append(pair)
    origin = raw["cases"][0]["view"]["origin"]
    result = dict(vi_origin=origin, vi_bank=origin//MIB, stamps=stamps, boot=boot,
                  aliases=aliases, guard_half_lines=guard, trains=trains, by_size={},
                  units="CP0 Count unless marked, delta is same bank minus separate bank",
                  bursts=bursts, matched=pairs)
    for kb in (16,64):
        r = [p for p in pairs if p["bytes"] == kb*1024]
        rows = [p for p in bursts if p["bytes"] == kb*1024]
        out = dict(matched=contrasts(r),
                   by_direction={d:contrasts([p for p in r if p["direction"]==d])
                                 for d in ("forward","reverse")}, all_groups={})
        for where in ("same","partial","different"):
            for state in ("active","blank","edge"):
                group = [p for p in rows if p["where"]==where and p["scan"]==state and not p["alias"]]
                if group:
                    out["all_groups"][where+"_"+state] = summary(p["rate"] for p in group)
        for flag, key in ((True,"alias"),(False,"others")):
            sample = [p for p in rows if p["alias"]==flag]
            out[key] = dict(final_bracket=summary(p["final_bracket"] for p in sample),
                            service=summary(p["mid"] for p in sample))
        # Estimate the cost of any predicted polling alias relative to its own
        # measured destination/scan class, without using physical MiB boundaries.
        diffs = []
        for p in rows:
            if p["alias"] and p["scan"] != "edge":
                ref = [t["mid"] for t in rows if not t["alias"] and t["case"]==p["case"]
                       and t["where"]==p["where"] and t["scan"]==p["scan"]]
                if ref:
                    diffs.append(p["mid"] - median(ref))
        out["alias_vs_same_group"] = summary(diffs)
        result["by_size"][str(kb)] = out
    return result


def metrics(result):
    vals = dict(vi_bank=result["vi_bank"], requests=len(result["bursts"]),
                paired=len(result["matched"]), aliases=len(result["aliases"]))
    for kb, grp in result["by_size"].items():
        for kind, item in grp["matched"].items():
            for field in ("n","near_MBps","far_MBps","mean_us","pct_delta","positive_min"):
                vals[f"pi{kb}_{kind}_{field}"] = item[field]
        if grp["alias_vs_same_group"]:
            vals[f"pi{kb}_alias_extra_count"] = grp["alias_vs_same_group"]["median"]
    return vals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("decoded", type=Path)
    ap.add_argument("--stamps", required=True, type=lambda s:int(s,0))
    ap.add_argument("--boot", required=True, type=lambda s:int(s,0))
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    data = json.loads(args.decoded.read_bytes())
    scored = score(data, args.stamps, args.boot)
    # Guard both ends with one extra scanline as a sensitivity.
    scored["guarded"] = score(data, args.stamps, args.boot, 2)["by_size"]
    args.output.write_text(json.dumps(scored, separators=(",",":"), allow_nan=False)+"\n")
    print(json.dumps(metrics(scored), indent=2, allow_nan=False))
