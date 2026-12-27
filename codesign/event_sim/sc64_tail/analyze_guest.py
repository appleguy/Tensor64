"""Check the chip PI master against independent CPU spans and the card timeline."""
import argparse
from bisect import bisect_left, bisect_right
from itertools import accumulate
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .analyze import COUNT_PER_TICK as C, HYBRID, PARTITIONS, check, parse, shape
    from .profile_guest import profile
else:
    from analyze import COUNT_PER_TICK as C, HYBRID, PARTITIONS, check, parse, shape
    from profile_guest import profile

PAGE = 128 * 1024
ENDS = list(accumulate(x * 512 for x in HYBRID))
WINDOW = ENDS[-1]
BANDS = [52224]*16 + [34816]*12
BAND_ENDS = tuple(accumulate(BANDS))
SWEEP = ("baseline", "look", "serial", "before", "after", "fast", "slow")


def chunks(windows=2):
    for index, length in enumerate(BANDS*windows):
        if index % 28 == 0:
            offset = 0
        while length:
            n = min(length, PAGE - offset % PAGE)
            yield index, offset, n
            offset += n
            length -= n


def fence(index, ends=ENDS):
    return len(ends)*(index//28) + bisect_left(ends, BAND_ENDS[index % 28])+1


def launch_allowed(band, head, look, bridge, windows=2, ends=ENDS):
    """No extra poll at A's final compute. Use the last completed observation."""
    return bool(look and band+1 < windows*28 and (band % 28 != 27 or bridge) and head >= fence(band+1, ends))


def batches(windows, barrier, width=11):
    """The middle boundary can withhold C until the whole B computation ends."""
    return [(0, width)] + [p for j in range(1, windows) for p in (
        [(2*width, width)] if barrier and j == 2 else [(width*j, 6), (width*j+6, width-6)])]


def check_reuse(first, jobs, band, head, retired, barrier, ends=ENDS):
    """The previous PI reader must have retired the entire overwritten prefix."""
    if first:
        width = len(ends)
        check(head >= (first//width)*width-2 and retired >= ends[first%width+jobs-1],
              "publication overlaps unacknowledged predecessor data")
        if first == 2*width and barrier:
            check(band == 56 and head == 2*width, "missing pair barrier")


def joined_overlap(launch, end, deadline, stop):
    """PI can hide only under the remaining compute after a nested read."""
    check(launch <= deadline and abs(stop-max(deadline, end)) <= 1, "invalid PI join")
    return min(end, deadline)-launch


def poll_window(visible, start, stop, old, head, sent):
    # The PI register word is sampled within the pin read. A concurrent
    # retirement can appear on either side. Exclude the CPU polling cost.
    low = bisect_left(visible, start-1)
    high = bisect_right(visible, stop+1)
    check(old <= head <= sent and low <= head <= high and old < sent,
          "HEAD impossible at this PI read")


def decode(lines, spans):
    """Close the simulation time budget without using physical HEAD times."""
    lines = list(lines)
    sim = parse(lines, guest=True)
    bridge = any(l.strip() == "GUEST_BRIDGE,1" for l in lines)
    quad = [int(l.split(",")[1]) for l in lines if l.startswith("GUEST_QUAD,")]
    check(quad in ([], [0], [1]) and not (quad and bridge), "invalid window selection")
    windows = 4 if quad else 2
    total = 28*windows
    barrier = quad == [1]
    ends = tuple(accumulate(n*512 for n in shape(sim["plan"].get("partition", 0))))
    width = len(ends)
    geometry = batches(windows, barrier, width)
    tiles = [int(l.split(",")[1]) for l in lines if l.startswith("GUEST_MID_TILE,")]
    check(not tiles or (len(tiles) == 1 and bridge and 0 < tiles[0] < 24), "invalid probe setting")
    mid = tiles[0] if tiles else 0
    arm, = sim["arms"]
    rows = [(k, tuple(map(int, fields))) for k, *fields in
            (s.strip().split(",") for s in lines) if k.startswith("GW_")]
    check(rows and rows[0][0] == "GW_PLAN" and rows[-1][0] == "GW_DONE",
          "incomplete guest log")
    look, idle, extra, turn, delay = rows[0][1]
    wall, npoll, npi, nlook, words, origin = rows[-1][1]
    check(look in (0, 1) and (not bridge or look) and idle == 5000 and extra >= 0 and turn >= 0 and delay >= 0,
          "invalid guest settings")
    check(words == arm["pi_words"] == WINDOW*windows//2 and npi == 37*windows and origin+wall < sim["cycles"],
          "wrong pin transaction count or terminal")
    regs = [r["status"] - origin for r in arm["internal"]]
    raw = [max(r["dat"], r["dma"]) - origin for r in arm["internal"]]
    check(len(spans) in (56, total) and [s[0] for s in spans] == list(range(len(spans))),
          "missing CPU profile")
    check(len(regs) == width*windows, "wrong number of SD descriptors")
    spans = spans*(total//len(spans))
    pub, observed, ids, polls, cpu, transfers = [], [], [], [], [], []
    expected = iter(chunks(windows))
    head = sent = prior = pi = hidden = 0
    ack = [0]*windows
    pending_prep = 0
    received = [0]*total
    nested = probe = None
    required = None
    for key, values in rows[1:-1]:
        band = len(cpu)
        if nested:
            check(key == "GW_CONSUME", "bus action inside a carried PI")
        if probe:
            check(key in ("GW_PI", "GW_CONSUME"), "extra action after mid-band read")
        if required is not None:
            check(key == "GW_POLL", "missing post-PI or post-compute poll")
        elif pending_prep:
            prior += pending_prep
            pending_prep = 0
        if key == "GW_PUB":
            first, jobs, dispatch, observed_head, retired, start, end = values
            check(len(pub) < len(geometry) and (first, jobs) == geometry[len(pub)]
                  and (dispatch, observed_head, retired) == (band, head, ack[first//width-1] if first else 0)
                  and prior <= start < end, "incorrect publication or ACK")
            check_reuse(first, jobs, band, head, retired, barrier, ends)
            if first == width+6:
                check(start >= delay, "early tail publication")
            pub.append(dict(first=first, band=band, ack_sectors=retired//512,
                            head=head, start=start*C, end=end*C))
            sent += jobs
            prior = end
        elif key == "GW_POLL":
            kind, start, end, old, new, tail = values
            check((old, tail) == (head, sent) and prior <= start < end-extra
                  and (kind == (required or 0) or (required is None and kind == 4)),
                  "wrong poll phase or ring state")
            if kind == 4:
                check(mid and band == 33 and old < fence(34) <= sent and
                      received[33] == BANDS[5], "unnecessary or premature mid-band read")
                probe = (prior, start, end)
            if kind == 0:
                check(head < fence(band, ends) and start-prior >= idle, "idle with a ready band")
            poll_window(regs, start, end-extra, old, new, sent)
            polls.append(dict(kind=kind, lo=start*C, hi=end*C, old=old, new=new))
            observed.extend([end]*(new-old))
            head, prior, required = new, end, None
        elif key == "GW_PI":
            index, offset, size, carry, start, end = values
            check((index, offset, size) == next(expected, None) and prior <= start < end
                  and head >= fence(index, ends) and carry in (0, 1) and index == band+carry,
                  "wrong band, page, offset or HEAD release")
            transfers.append(dict(index=index, offset=offset, bytes=size, start=start*C,
                                  end=end*C, nested=bool(carry)))
            received[index] += size
            pi += end-start
            ack[index//28] = offset+size
            if carry:
                check(look and (index % 28 or (bridge and ack[0] == WINDOW and sent >= 17))
                      and received[index] == size, "unexpected lookahead")
                nested = (start, end)
                ids.append(index)
            else:
                prior = end
                required = 1 if head < sent else None
        elif key == "GW_CONSUME":
            index, start, deadline, stop, carry, seen = values
            can_launch = launch_allowed(band, head, look, bridge, windows, ends)
            paused = 0
            if probe:
                before, lo, hi = probe
                check(before <= start and abs(lo-start-spans[33][1]*mid//24) <= 1,
                      "probe outside selected tile")
                paused = hi-lo
            elif mid and band == 33:
                check(can_launch, "missing mid-band read")
            check(band == index < total and received[index] == BANDS[index % 28]
                  and head == seen and head >= fence(band, ends)
                  and (probe or prior <= start) and deadline-start == spans[band][1]+paused
                  and carry == bool(nested) == can_launch, "inconsistent launch or compute")
            allowed = probe[2] if probe else start
            launch, end = nested or (allowed, allowed)
            check(allowed == launch, "incorrect PI launch time")
            hidden += joined_overlap(launch, end, deadline, stop)
            cpu.append((start, deadline))
            prior, nested, probe = stop, None, None
            pending_prep = spans[band][2]
            required = (3 if carry else 2) if head < sent else None
        else:
            raise ValueError(f"unknown guest record {key}")
    check(len(cpu) == total and prior == wall == cpu[-1][1] and required is None
          and sent == head == width*windows and len(pub) == len(geometry) and len(polls) == npoll
          and len(ids) == nlook and len(transfers) == npi and next(expected, None) is None,
          "incomplete guest")
    compute = sum(hi-lo for lo, hi in cpu)
    prep = sum(x[2] for x in spans)
    exposed = pi-hidden
    other = wall-compute-prep-exposed
    check(other >= 0, "overlap charged twice")
    jobs = [dict(job=j, raw_close=raw[j]*C, visible=regs[j]*C, observed=observed[j]*C,
                 poll_delay=(observed[j]-regs[j])*C, dat_ns=r["dat_ns"], gap_ns=r["gap_ns"],
                 status_delay=r["status_count"]) for j, r in enumerate(arm["jobs"])]
    summary = dict(total_count=wall*C, consumer_count=compute*C, gate_count=prep*C,
                   pi_pin_count=pi*C, hidden_count=hidden*C, exposed_pi_count=exposed*C,
                   other_count=other*C, a_end=cpu[27][1]*C, b_first_pi=transfers[37]["start"],
                   b_pub=pub[1]["end"], tail_pub=pub[2]["end"],
                   b6_slack=jobs[width+5]["raw_close"]-pub[2]["end"], b6_b7_ns=jobs[width+6]["gap_ns"],
                   b_last_head=observed[2*width-1]*C, raw_end=raw[-1]*C, tail_count=(wall-observed[-1])*C,
                   polls=npoll, look_count=nlook, minfill=arm["minfill"],
                   trace_changes=arm["trace_changes"])
    if quad:
        summary.update(barrier=int(barrier), b_end=cpu[55][1]*C,
                       c_pub=pub[3]["end"], c_first_head=observed[2*width]*C,
                       c_first_ready=transfers[74]["end"], c_end=cpu[83][1]*C,
                       d_last_head=observed[-1]*C)
        summary[f"b{width}_c1_ns"] = jobs[2*width]["gap_ns"]
        if "scale" in sim["plan"]:
            summary.update(tick_ns=sim["plan"]["scale"]*10,
                           phase_spread=sim["plan"]["phase_spread"], trace_records=arm["trace_records"],
                           b_raw=jobs[2*width-1]["raw_close"], c_first_raw=jobs[2*width]["raw_close"],
                           c_raw=jobs[3*width-1]["raw_close"], d_first_raw=jobs[3*width]["raw_close"])
            summary[f"a{width}_b1_ns"] = jobs[width]["gap_ns"]
            summary[f"c{width}_d1_ns"] = jobs[3*width]["gap_ns"]
    if mid:
        taken = [p for p in polls if p["kind"] == 4]
        summary.update(tile=mid, probe_count=len(taken),
                       probe_elapsed=sum(p["hi"]-p["lo"] for p in taken),
                       probe_hit=int(bool(taken and 34 in ids)))
    return dict(plan=sim["plan"], look=bool(look), delay=delay, turn=turn, summary=summary,
                launch_ids=ids, jobs=jobs, publications=pub, transfers=transfers, polls=polls)


def compare(run, cases):
    """Residuals are hardware minus model, in N64 Count unless labeled."""
    jobs = len(run["jobs"])
    check(cases and jobs in (22, 40, 44) and all(len(c["observed_ticks"]) == jobs for c in cases),
          "missing or mismatched physical control")
    shared = ("total_count", "b_pub", "a_end", "consumer_count", "gate_count",
              "exposed_pi_count", "b_first_pi", "b_last_head", "tail_count", "polls", "look_count")
    if jobs in (40, 44):
        shared += ("b_end", "c_pub", "c_first_head", "c_first_ready", "c_end", "d_last_head")
    delta = {k: mean(c[k] for c in cases)-run["summary"][k] for k in shared}
    launches = set(run["launch_ids"])
    by_case = {c["case"]: dict(added=sorted(set(c["launch_ids"])-launches),
                               missing=sorted(launches-set(c["launch_ids"]))) for c in cases}
    heads = [mean(c["observed_ticks"][i] for c in cases)-j["observed"]
             for i, j in enumerate(run["jobs"])]
    return dict(delta=delta, launches=by_case, observed_delta=heads,
                head_mae=mean(map(abs, heads)))


def analyze(folder, gated, active):
    check(all(r["timing_usable"] and r["mode"] == "image_c" for r in (gated, active)),
          "physical controls required")
    runs, metrics = {}, {}
    profiles = {b: list(profile(gated, "gated", b)) for b in (True, False)}
    for name in SWEEP:
        with (folder/(name+".log")).open() as f:
            r = runs[name] = decode(f, profiles[name in ("serial", "look")])
        check(r["look"] == (name != "serial") and r["plan"]["pi_gap"] ==
              {"fast": 0, "slow": 650}.get(name, 450) and
              r["delay"] == {"before": 8000000, "after": 9000000}.get(name, 0),
              "unexpected sweep settings")
        metrics.update({name+"_"+k: v for k, v in r["summary"].items()})
        check(all(r["plan"][k] == runs["baseline"]["plan"][k]
                  for k in ("lat", "busy", "gap", "ncr")) and
              r["turn"] == runs["baseline"]["turn"], "changed common service")
    controls = dict(baseline=(gated, "gated"), look=(active, "look"), serial=(active, "serial"))
    for name, (actual, arm) in controls.items():
        run = runs[name]
        result = run["hardware"] = compare(run, [c for c in actual["cases"] if c["arm"] == arm])
        metrics[name+"_head_mae"] = result["head_mae"]
        metrics.update({name+"_residual_"+k: v for k, v in result["delta"].items()})
    metrics["predicted_saving"] = metrics["serial_total_count"]-metrics["look_total_count"]
    metrics["actual_saving"] = active["summary"]["look"]["saved_vs_serial"]
    metrics["saving_residual"] = metrics["actual_saving"]-metrics["predicted_saving"]
    metrics["delayed_tail_cost"] = metrics["after_total_count"]-metrics["baseline_total_count"]
    return dict(metrics=metrics, runs=runs)


def compare_raw(run, capture, arm):
    """Keep both marker-alignment limits for the physical close."""
    traced = [c for c in capture["cases"] if c["arm"] == arm and c["watch"]["on"]]
    check(capture["trace_usable"] and traced, "missing physical Type 5 data")
    result = {}
    for case in traced:
        data = []
        for j, obs in zip(run["jobs"], case["trace"]["jobs"], strict=True):
            check(obs["job"] == j["job"], "unordered trace")
            data.append(dict(job=j["job"], raw_close=[b-j["raw_close"] for b in obs["endpoint_count"]],
                             observed=obs["observed_count"]-j["observed"],
                             dat_ns=obs["dat_ns"]-j["dat_ns"],
                             gap_ns=obs["gap_ns"]-j["gap_ns"] if j["job"] else None))
        result[case["case"]] = data
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("gated", type=Path)
    p.add_argument("active", type=Path)
    p.add_argument("--watch", type=Path)
    p.add_argument("--active-watch", type=Path)
    args = p.parse_args()
    result = analyze(args.folder, json.loads(args.gated.read_text()), json.loads(args.active.read_text()))
    for path, name, arm in [(args.watch, "baseline", "gated"), (args.active_watch, "look", "look"),
                            (args.active_watch, "serial", "serial")]:
        if path:
            run = result["runs"][name]
            traces = run["raw_residuals"] = compare_raw(run, json.loads(path.read_text()), arm)
            for key in ("dat_ns", "gap_ns"):
                result["metrics"][name+"_"+key+"_mae"] = mean(
                    abs(row[key]) for data in traces.values() for row in data if row[key] is not None)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
