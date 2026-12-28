"""Bound a single ordered Q6 readout on the saved aligned-fused V8 witness."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import median

from .v6_tied import layout


def marginal(first_wire, lead, candidate_wire=None, extra_cpu=0):
    """Signed saving from moving one paid launch. Lead is work after issue."""
    wire = first_wire if candidate_wire is None else candidate_wire
    return first_wire - max(0, wire-lead) - extra_cpu


def calendar(trace):
    """Extract modeled owner and dependency boundaries in original Count."""
    head = trace["readout_start"]
    hz = trace["hz"]
    layer = trace["layers"][-1]["layer"]
    spans = trace["spans"]
    pre = [s for s in spans if s[1] <= head and s[3].startswith(f"L{layer} ")]
    combine = next(s for s in pre if s[3] == f"L{layer} combine")
    last_consumer = max((s for s in pre if "consumer" in s[2]), key=lambda s: s[1])
    ack = max(s[1] for s in pre if "PI join · ACK" in s[3])
    pi_end = max(s[1] for s in pre if "pi" in s[2])
    last_sd = max((s[1] for s in spans if s[0] < head and "sd" in s[2]), default=0)
    if (last_consumer[1] != combine[0] or combine[1] != head
            or max(ack, pi_end, last_sd) > last_consumer[0]
            or trace["layers"][-1]["expert_end"] != combine[0]):
        raise ValueError("unproved terminal window")
    outputs = [s for s in spans if s[0] >= head]
    by_name = {s[3]: s for s in outputs}
    prep = by_name["Prepare one Q6 vocabulary vector"]
    issue = by_name["Open first output PI"]
    cold = by_name["Read first output band"]
    if not head == prep[0] < prep[1] == issue[0] < issue[1] == cold[0]:
        raise ValueError("head setup is not the known sequential control")
    repeated = [s for s in outputs if "successor transfer estimate" in s[3]]
    terms = Counter()
    for start, end, owners, label in outputs:
        duration = end-start
        if "successor transfer estimate" in label:
            continue
        if "pi" in owners:
            terms["first_pi"] += duration
        else:
            terms[owners[0]] += duration
    consumers = [s for s in outputs if "consumer" in s[2]]
    bands = layout(0)
    if len(consumers) != len(bands) or len(repeated) != len(bands)-1:
        raise ValueError("vocabulary or head policy changed")
    if (sum(terms.values()) != trace["ticks"]-head
            or any(wire[0] != work[0] or wire[1] > work[1]
                   for wire, work in zip(repeated, consumers))):
        raise ValueError("the saved overlap no longer closes")
    steady = []
    for current, following, (_, rows) in zip(consumers, consumers[1:], bands[1:]):
        # All time through the next join entry can absorb successor PI.
        n = len(steady)+1
        join = by_name[f"Output {n} · {rows} rows join"]
        steady.append(dict(work=current[1]-current[0], bytes=rows*630,
                           lead=join[0]-current[0]))
        if not current[1] <= join[0] <= join[1] <= following[0]:
            raise ValueError("join cannot causally release next band")
    return dict(hz=hz, readout_count=trace["ticks"]-head, trace=trace["id"],
                step=trace["step"], reader=trace["reader"],
                relative_count=dict(last_sd=last_sd-head, last_expert_pi_end=pi_end-head,
                                    last_expert_ack_end=ack-head,
                                    last_expert_launch_safe=last_consumer[0]-head,
                                    combine_start=combine[0]-head, prep_end=prep[1]-head,
                                    first_issue=issue[0]-head, first_join=cold[1]-head),
                first_wire=cold[1]-cold[0], launch=issue[1]-issue[0],
                prep=prep[1]-prep[0], terms=dict(terms), steady=steady,
                pi_bytes=sum(rows*630 for _, rows in bands),
                head_requests=len(bands), tail_rows=bands[-1][1])


def signed_clocks(panel):
    """Return separate physical matched-shape centers and active work spread."""
    if panel["evidence"] != "MEASURED-PHYS":
        raise ValueError("expected physical signed Q6 timings")
    out = {}
    for key in ("dn6/signed", "head6/signed", "head6/legacypos"):
        shape = panel["details"][key]
        centers = {arm: median(c["work"] for c in shape["cases"]
                               if c["bank"] == "d" and c["arm"] == arm)
                   for arm in ("i", "a")}
        out[key] = dict(idle=centers["i"], active=centers["a"],
                        paired_active_extra=shape["d_active_minus_idle"]["median"]["work"])
    return out


def guarded_slots():
    """Linked lease fixture addresses. Bounds remain conditional in production."""
    starts = (0x600000, 0x620000)
    banks = ("bank6", "bank6")
    slots = tuple((start,start+80_768) for start in starts)
    owners = {"heap": (0,0x600000), "stack": (0x7f0000,0x800000),
              "folded_hint": (0x680000,0x6c0000)}
    if any(max(a,c) < min(b,d) for a,b in slots for c,d in owners.values()):
        raise ValueError("fixed readout slot collides with modeled owner")
    # The retired historical staging proposal is a contradiction, not free RAM.
    old_hot = (0x62c000,0x660000)
    overlap = sum(max(0,min(b,old_hot[1])-max(a,old_hot[0])) for a,b in slots)
    return dict(spans=slots, payload_start=tuple(a+64 for a,_ in slots), banks=banks,
                matched_cap=80_640, payload=65_520, old_hot_overlap_bytes=overlap,
                new_slots_required=0, new_reserved_bytes=0)


def price(trace, panel):
    result = calendar(trace)
    steady = result.pop("steady")
    hz = result["hz"]
    first = result["first_wire"]
    t = result["relative_count"]
    leads = dict(prep_only=result["prep"], after_final_dn6=t["prep_end"]-t["combine_start"],
                 before_final_dn6=t["prep_end"]-t["last_expert_launch_safe"])
    clocks = signed_clocks(panel)
    # Differential bridge within signed panel. Preserve the measured stream's
    # other components and leave its 72-row tail consumer unchanged.
    bridge = clocks["head6/signed"]["active"]-clocks["head6/legacypos"]["active"]
    rates = {"saved": first, "wide_disjoint_50": 65520*hz/50e6,
             "wide_shared_48_33": 65520*hz/48.33e6}
    trials = {}
    for key, wire in rates.items():
        # Each scenario uses a matched-rate late-issue comparator.
        trials[key] = {site: {"lead_count": lead, "residual_count": max(0, wire-lead),
                              "gross_count": marginal(wire,lead),
                              "net_250_count": marginal(wire,lead,extra_cpu=250)}
                       for site, lead in leads.items()}
        loss = Counter()
        for band in steady:
            next_wire = wire*band["bytes"]/65520
            lead = band["lead"]+bridge
            loss["wire"] += next_wire
            loss["exposed"] += max(0, next_wire-lead)
            loss["recoverable_5000"] += min(5000,max(0,lead-next_wire))
            loss["recoverable_infinite"] += min(band["work"]+bridge,max(0,lead-next_wire))
        trials[key]["signed_steady"] = dict(interior_exposed_count=loss["exposed"],
                                            total_wire_count=loss["wire"]+wire,
                                            recoverable_5000_count=loss["recoverable_5000"],
                                            recoverable_infinite_count=loss["recoverable_infinite"])
    result.update(placement=guarded_slots(), clocks=clocks, signed_bridge_per_full_count=bridge,
                  signed_head_count=result["readout_count"]+307*bridge,
                  optimistic_two_band_missing_count=max(0,2*first-(t["prep_end"]-t["last_expert_ack_end"])),
                  trials=trials)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("trace", type=Path, nargs="+")
    args = parser.parse_args()
    panel = json.loads(args.panel.read_text())
    print(json.dumps([price(json.loads(path.read_text()),panel) for path in args.trace],
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
