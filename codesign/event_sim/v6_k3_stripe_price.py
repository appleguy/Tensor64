"""Price V6KV through the common K3, V0 and both V1 fragments completion.

The guest samples PI status at the V0 seam and reuses that observation on
an idle hit. Only the CPU-facing brackets contribute to the elapsed sum.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import fmean, median
import sys

REPO = Path(__file__).resolve().parents[2]
SUPPORT = [str(REPO/p) for p in ("scripts", "benchmarks/n64/tinybrain", "codesign/event_sim")]
sys.path[:0] = SUPPORT
try:
    import v6_k3_stripe_log as guest
finally:
    del sys.path[:len(SUPPORT)]


ROM = "b6dffa2756d7d719f147a7f7bc3a1e63cde8321c84bb3c03e7cb0b5720b0998d"
ROM_BYTES = 966656
TARGET = "v6-k3-stripe"
COLOR_TARGET = "v6-k3-color"
COLOR_ROM = "0c096a3597037f2b82d401d24843fbfdf1d21731c6139a8c9d0921b0bda455b2"
HZ = 46_875_000
ORDER = "cpllpcpcllcp"
PI = ("k3", "v1h", "v1l")
WORK = ("k2", "k3", "v_first", "v_last")
HOST = ("issue", "join", "clear")
ADDITIVE = (*WORK, "seam", *HOST, "unresolved", "exit")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(capture):
    x = capture["result"]
    color = capture.get("target") == COLOR_TARGET
    target, pin, boot, terminal = ((COLOR_TARGET, COLOR_ROM, guest.COLOR_BOOT, guest.COLOR_END)
                                   if color else (TARGET, ROM, guest.BOOT, guest.END))
    require(capture.get("rom_zhash") == pin and capture.get("rom_bytes") == ROM_BYTES
            and capture.get("target") == capture.get("state") == target
            and capture.get("evidence") == "physical-capture" and capture.get("action") == "capture"
            and capture.get("status") == "complete" and capture.get("phase") == "done"
            and capture.get("readback_verified") and capture.get("sram_before")
            and capture["sram_before"] == capture.get("sram_after"), "expected the accepted physical V6KV capture")
    require(x["terminal"] == capture["terminal"] == terminal and x["timing_usable"] and x["units"] == "Count"
            and x["mode"] == x["image"]["mode"] == "image_c" and x["image"]["ok"] == 1
            and x["image"]["boot"] == 0x03071240 and x["image"]["tuned"] == 0x000f0028
            and x["image"]["fast_raw"] >> 16 == 0x5b00 and x["image"]["trace_raw"] >> 16 == 0x0800,
            "wrong V6KV image")
    geom = {k:dict(part=k, src=src, dst=dst, bytes=n, wr_len=n-1) for k,(src,dst,n) in guest.PACKETS.items()}
    require(x["boot"] == boot and x["plan"] == guest.PLAN and x["plan"]["arms"] == ORDER
            and x["geometry"] == geom and x["warmup_ids"] == list(range(3))
            and x["measured_ids"] == list(range(3,12)) and len(x["profiles"]) == len(x["cases"]) == 12,
            "wrong V6KV layout or population")
    for i,(p,c) in enumerate(zip(x["profiles"], x["cases"], strict=True)):
        guest.check_profile(dict(p, **{"pass": p["id"]}), x["image"], i)
        require(c["id"] == i and c["arm"] == ORDER[i] and c["check"] == dict(
                    id=i, kraw_bad=0, kout_bad=0, vout_bad=0, bytes_bad=0, guard_bad=0, dmem_bad=0, ok=1)
                and [(v["id"],v["part"]) for v in c["pi"]] == [(i,k) for k in PI]
                and (not i or 0 < (c["start"]-x["cases"][i-1]["end"]) % 2**32 < 2**31)
                and guest.timeline(c,c["pi"],p["window"]) == c["total"], "wrong V6KV case or chronology")
    return x


def decompose(c):
    """A disjoint wall and nested observations relative to the same u32 start."""
    def age(t):
        return (t-c["start"]) % 2**32

    work = {k:(age(c[k+"_lo"]),age(c[k+"_hi"])) for k in WORK}
    ready, total = age(c["ready"]), age(c["end"])
    spans = dict(work, seam=(age(c["seam_lo"]),age(c["seam_hi"])), exit=(ready,total))
    probe = {"p":"k3", "l":"v1h"}.get(c["arm"])
    transfers = {}
    for v in c["pi"]:
        part = v["part"]
        issue, length, join, idle, end = (age(v[k]) for k in ("issue","len","join","idle","end"))
        sampled = bool(c["hit"] and part == probe)
        # finish_pi(sampled) reuses the status read that starts at seam_lo.
        # Count it under seam alone. The rest of the join begins at seam_hi.
        observed = spans["seam"][1] if sampled else join
        spans[part+"_issue"] = (issue,length)
        spans[part+"_join"] = (observed,idle)
        spans[part+"_clear"] = (idle,end)
        overlap = {k:max(0,min(hi,join)-max(lo,length)) for k,(lo,hi) in work.items()}
        transfers[part] = dict(status=v["status"], busy=bool(v["status"] & 3), seam_observation=sampled,
                               before_probe=join-length, overlap=overlap,
                               observed_join=idle-join, reservation=end-issue)
    # Keep instrumentation, call and return gaps distinct from measured work.
    counts, gaps, cursor = {}, [], 0
    for k,(lo,hi) in sorted(spans.items(), key=lambda x:x[1]):
        require(cursor <= lo < hi <= total, "overlap or reversed V6KV interval")
        if cursor < lo:
            gaps.append(dict(before=k, start=cursor, stop=lo, count=lo-cursor))
        counts[k] = hi-lo
        cursor = hi
    for k in HOST:
        counts[k] = sum(counts[p+"_"+k] for p in PI)
    for p in PI:
        counts[p+"_cpu"] = sum(counts[p+"_"+k] for k in HOST)
    counts.update(ready=ready, total=total, unresolved=sum(g["count"] for g in gaps),
                  consumers=sum(counts[k] for k in WORK), v0=counts["v_first"]+counts["v_last"],
                  pi_cpu=sum(counts[k] for k in HOST))
    require(cursor == total == sum(counts[k] for k in ADDITIVE)
            and counts["pi_cpu"] == sum(counts[p+"_cpu"] for p in PI)
            and ready == counts["consumers"]+counts["pi_cpu"]+counts["seam"]+counts["unresolved"],
            "unbalanced V6KV wall")
    return dict(id=c["id"], arm=c["arm"], warmup=c["id"] < 3, probe=probe, hit=c["hit"],
                fallback=probe is not None and not c["hit"], seam_status=c["seam_status"],
                counts=counts, pi=transfers, gaps=gaps, spans=spans)


def summary(rows):
    return {fn.__name__:{k:fn(row[k] for row in rows) for k in rows[0]} for fn in (min,median,fmean,max)}


def compare(cases, ref, alt):
    pairs = []
    for offset in range(0,12,3):
        group = {v["arm"]:v for v in cases[offset:offset+3]}
        a, b = group[ref], group[alt]
        delta = {k:v-b["counts"][k] for k,v in a["counts"].items()}
        require(delta["total"] == sum(delta[k] for k in ADDITIVE), "unbalanced paired intervals")
        pairs.append(dict(ids=[a["id"],b["id"]], included=bool(offset), hit=[a["hit"],b["hit"]],
                          fallback=[a["fallback"],b["fallback"]], difference=delta))
    all_rows = [p["difference"] for p in pairs]
    kept = all_rows[1:]
    return dict(reference=ref, candidate=alt, pairs=pairs, **summary(kept),
                all_median=summary(all_rows)["median"], wins=sum(r["total"] > 0 for r in kept),
                losses=sum(r["total"] < 0 for r in kept), ties=sum(r["total"] == 0 for r in kept))


def trace_reference(trace):
    """Read the existing b01 L3 calendar for a separate fixed-cost comparison."""
    require((trace["id"], trace["step"], trace["live"], trace["hz"], trace["decode_value"]["mode"])
            == ("b01",1,34,HZ,"stripe32"), "wrong stripe32 trace")

    def event(prefix, suffix):
        found = [(lo,hi) for lo,hi,_,name in trace["spans"] if name.startswith("L3 "+prefix)
                 and name.endswith(suffix)]
        require(len(found) == 1, "missing or repeated calendar event")
        return found[0]

    start, length = event("K3 part 1/1 ", "28416 B issue")
    k2_start, k2_end = event("K2 × ", "exact Q4")
    wire_lo, wire_hi = event("K3 part 1/1 ", "28416 B transfer")
    high_lo, high_hi = event("V1 part 1/2 ", "34816 B transfer")
    v_start, v_stop = event("V0 × ", "ordered FP32")
    low_lo, low_hi = event("V1 part 2/2 ", "17408 B transfer")
    join, ready = event("V1 part 2/2 ", "17408 B join")
    require(start < length == wire_lo == k2_start < k2_end < wire_hi < high_lo == v_start
            < high_hi < v_stop < low_lo < low_hi == join < ready, "changed L3 control dependency")
    return dict(evidence="SIM-CONDITIONAL", start=start, ready=ready, wall=ready-start,
                k3_after_k2=wire_hi-k2_end, v1_low_wire=low_hi-low_lo,
                scope="Gross serialized wire only. Retain all issues, joins and consumers. "
                      "Neither saving is additional to measured wall differences.")


def score(capture, trace=None):
    result = validate(capture)
    rows = [decompose(c) for c in result["cases"]]
    kept = rows[3:]
    arms = {arm:summary([r["counts"] for r in kept if r["arm"] == arm]) for arm in "cpl"}
    paired = dict(p=compare(rows,"c","p"), l=compare(rows,"c","l"), p_l=compare(rows,"p","l"))
    metrics = dict(hz=HZ, cases=len(rows), retained=len(kept), triplets=3,
                   timed_pi_bytes=sum(result["geometry"][p]["bytes"] for p in PI))
    for a, totals in arms.items():
        arm = [r for r in kept if r["arm"] == a]
        metrics.update({a+"_"+k:v for k,v in totals["median"].items()})
        metrics[a+"_hits"] = sum(r["hit"] for r in arm)
        metrics[a+"_fallbacks"] = sum(r["fallback"] for r in arm)
        for part in PI:
            metrics[a+"_"+part+"_busy"] = sum(r["pi"][part]["busy"] for r in arm)
    for data in paired.values():
        tag = data["reference"]+"_"+data["candidate"]+"_"
        metrics.update({tag+k:v for k,v in data["median"].items()})
        metrics.update({tag+k:data[k] for k in ("wins","losses","ties")})
        metrics.update({tag+k+"_total":data[k]["total"] for k in ("min","max","fmean","all_median")})
        metrics[tag+"saved_ms"] = data["median"]["total"]*1000/HZ
    report = dict(evidence="MEASURED-PHYS", units="Count", hz=HZ, target=capture["target"],
                  rom_zhash=capture["rom_zhash"],
                  terminal=result["terminal"], geometry=result["geometry"], plan=result["plan"],
                  revision=capture["revision"], firmware=capture["firmware"], cases=rows, arms=arms,
                  paired=paired, metrics=metrics, additive=ADDITIVE,
                  sign="Reference minus candidate within each triplet. Positive saves time.",
                  scope="From before K3 issue until after both V1 fragments join. K2 and V0 were landed earlier. "
                        "Status is charged once at the seam. PI reservations and pre-probe overlaps are nested. "
                        "Busy is the first status at the final join, which reuses an idle seam hit. "
                        "Join also includes polling and observation overhead. "
                        "Per-case sums are exact. Component medians need not sum to the median total.")
    if trace is not None:
        report["trace_reference"] = trace_reference(trace)
    return report


def placement_change(control, relocated):
    """Hold the issue policy fixed when comparing linked loop placement.

    These are two separate runs with the same triplet order. Pair by case
    index to show repeat variation, and retain the arm medians separately.
    """
    for report, name, pin in ((control, TARGET, ROM), (relocated, COLOR_TARGET, COLOR_ROM)):
        require((report["target"], report["rom_zhash"], report["evidence"]) ==
                (name, pin, "MEASURED-PHYS"), "expected the two distinct loop placements")
    require(all(control[k] == relocated[k] for k in ("plan", "geometry", "hz", "firmware")),
            "changed workload or unit across placements")
    changes = {arm: [] for arm in "cpl"}
    for a, b in zip(control["cases"], relocated["cases"], strict=True):
        require((a["id"], a["arm"], a["warmup"]) == (b["id"], b["arm"], b["warmup"]),
                "changed warmup or service order")
        if a["warmup"]:
            continue
        delta = {k: a["counts"][k] - b["counts"][k]
                 for k in ("total", "k2", "k3", "k3_join", "v0", "pi_cpu", "consumers")}
        changes[a["arm"]].append(dict(id=a["id"], difference=delta))
    for arm, entries in changes.items():
        require(len(entries) == 3, "missing placement comparison")
        pairs = summary([e["difference"] for e in entries])
        tag = "placement_" + arm + "_"
        for k, v in pairs["median"].items():
            relocated["metrics"][tag + k] = v
        for k in ("min", "max"):
            relocated["metrics"][tag + k + "_total"] = pairs[k]["total"]
    relocated["placement"] = dict(original=ROM, pairs=changes,
        scope="Raw V6KV minus V6KC by steady case ID. Distinct captures, same issue policy.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, help="optional b01 ordered stripe32 signed trace")
    p.add_argument("--original", type=Path, help="V6KV score for the matched V6KC placement comparison")
    args = p.parse_args()
    trace = json.loads(args.trace.read_text()) if args.trace else None
    report = score(json.load(sys.stdin), trace)
    if args.original:
        placement_change(json.loads(args.original.read_text()), report)
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()

# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.194
