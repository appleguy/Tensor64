"""Join the Image C simulation's internal events, PI-read recorder and guest bounds."""
import argparse
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .calibrate import HYBRID, fit, traces
else:
    from calibrate import HYBRID, fit, traces

PLAN = "busy lat gap pi_gap jobs sectors ncr"
TAIL = ("busy shared pi index sectors request dat_on dat dma_on dma drain last_take "
        "last_write writes peak remaining stop cmd_start cmd_end card_end head status stalls")
CHECK = "shared pi jobs mismatch reads bad minfill commands stops violations status"
COUNT_PER_TICK = 46.875 / 100
SHORT = (1, 16, 68)
PARTITIONS = (HYBRID, (144,) + (256,)*9, (204,) + (255,)*8 + (204,))


def check(ok, why):
    if not ok:
        raise ValueError(why)


def shape(partition):
    """Named historical layouts 0..2, or a prefix K with eight full middle reads."""
    if 0 <= partition < len(PARTITIONS):
        return PARTITIONS[partition]
    check(144 <= partition <= 256, "invalid SD partition")
    return (partition,) + (256,)*8 + (400-partition,)


def _fields(schema, values):
    return dict(zip(schema.split(), values, strict=True))


def retire(r, *, incoming=False, outgoing=False):
    """Validate supported chip-bench rows and partition interlocking waits."""
    check(r["sectors"] > 1 or not (incoming or outgoing), "CMD17 cannot share a command")
    raw = max(r["dat"], r["dma"])
    command = r["request"] == -1 if incoming else r["dma_on"] <= r["request"] < min(r["dat"], r["dma"])
    check(command and r["dat_on"] < r["dma_on"] < min(r["dat"], r["dma"]),
          "missing SD read or out-of-order edges")
    check(r["writes"] == r["sectors"]*256 and r["dma_on"] < r["last_write"] <= r["head"],
          "wrong SDRAM write count or last pin write")
    if r["shared"]:
        check(0 <= r["remaining"] <= r["peak"] <= 16 and
              r["last_write"] == r["last_take"] == r["drain"] >= r["dma"],
              "last collector drain did not match the last write")
    else:
        check(r["drain"] == r["last_take"] == -1 and r["last_write"] <= raw,
              "unexpected collector in direct path")
    drained = max(raw, r["drain"])
    if r["sectors"] == 1 or outgoing:
        check(all(r[k] == -1 for k in ("stop", "cmd_start", "cmd_end", "card_end")),
              "unexpected CMD12")
        released = drained
    else:
        check(r["stop"] == drained+3 and r["cmd_start"] == r["stop"]+1 and
              r["cmd_start"] < min(r["cmd_end"], r["card_end"]),
              "wrong stop-command sequence")
        # DAT0 release can precede the end of the command response.
        released = max(r["cmd_end"], r["card_end"])
    check(r["head"] == released+1 and r["status"] == released+2,
          "list retirement did not obey completion predicates")
    # In this bench a continuation is held from the last block through
    # drain and six sampled clocks of the successor's register setup.
    hold = (6 if incoming else 0) + (2+drained-raw if outgoing else 0)
    check(r["stalls"] == hold, "unexplained SD clock hold")
    return dict(index=r["index"], sectors=r["sectors"], dat_ns=10*(r["dat"]-r["dat_on"]),
                dma_ns=10*(r["dma"]-r["dma_on"]), remaining=r["remaining"],
                collect_ticks=drained-raw, stop_ticks=released-drained,
                busy_exposed_ticks=max(0, r["card_end"]-r["cmd_end"]),
                head_ticks=r["head"]-raw, status_ticks=r["status"]-raw,
                status_count=(r["status"]-raw)*COUNT_PER_TICK)


def _recorder_edges(events):
    """Apply the two 16-bit trace writes to the SD-only bench stream.

    A header request, its acknowledgement, the value request and its
    acknowledgement occupy four clocks with trace_ready high. An edge
    arriving within that period is still pending only if its level lasts.
    Keep the pin edges for interval and retirement scoring.
    """
    recorded = []
    for j, (edge, level) in enumerate(events):
        taken = max(edge, recorded[-1][0]+4) if recorded else edge
        check(j+1 == len(events) or taken < events[j+1][0], "coalesced Type 5 state")
        recorded.append((taken, level))
    return recorded


def verify_changes(internal, changes, scale):
    """Each timestamp shares one prescaler phase. Equal bins retain edge order."""
    check(len(internal) == len(changes) > 0, "missing Type 5 state transition")
    offsets = []
    for (edge, level), (stamp, value) in zip(internal, changes):
        check(value == level, "Type 5 state mismatch")
        offsets.append(edge-stamp*scale)
    spread = max(offsets)-min(offsets)
    if spread >= scale:
        low, high = offsets.index(min(offsets)), offsets.index(max(offsets))
        raise ValueError(f"Type 5 relative clock mismatch, spread {spread}, "
                         f"limits {[(j, internal[j], changes[j], offsets[j]) for j in (low, high)]}")
    return spread


def _arm(plan, rows, changes, trace, result):
    sectors = (SHORT if plan["jobs"] == 3 else
               shape(plan["partition"])*4 if plan["jobs"] == 40 else
               HYBRID*(plan["jobs"]//11))
    check([r["sectors"] for r in rows] == list(sectors) and sum(sectors) == plan["sectors"],
          "incorrect descriptor geometry")
    if plan["jobs"] in (40, 44) and "scale" not in plan:
        check(trace is None and not changes, "four-window experiment requires recorder off")
    else:
        check(trace is not None and trace[1:] == [len(changes), 2] and
              len(changes)+2 <= trace[0] < 2560, "bad recorder markers, length or capacity")
    shared, pi = result["shared"], result["pi"]
    joins = plan.get("joins", {})
    n, stops = len(rows), sum(x > 1 for x in sectors)-len(joins)
    check(result["status"] == (1 << 31 | n << 16 | n) and
          result["jobs"] == n and result["stops"] == stops and result["commands"] == stops+n-len(joins) and
          not any(result[k] for k in ("mismatch", "bad", "violations")) and
          (result["reads"] > 0) == bool(pi), "bad PI, SD or SDRAM result")
    decoded, internal = [], []
    prev = None
    for i, r in enumerate(rows):
        check((r["shared"], r["pi"], r["index"], r["busy"]) == (shared, pi, i, plan["busy"]),
              "wrong mode or job index")
        if i+1 in joins:
            check(joins[i+1] == r["head"], "command continuation before drain")
        job = retire(r, incoming=i in joins, outgoing=i+1 in joins)
        job["gap_ns"] = None if prev is None else (r["dat_on"]-prev)*10
        if prev is not None:
            check(r["dat_on"] > rows[i-1]["status"], "new job precedes retirement")
        prev = max(r["dma"], r["dat"])
        decoded.append(job)
        # Type 5 emits state changes, so same-tick transitions coalesce.
        events = {}
        for key, bit in (("dat_on", 2), ("dma_on", 1), ("dat", 2), ("dma", 1)):
            events[r[key]] = events.get(r[key], 0) ^ bit
        # At a continued read the receiver holds the SD clock on the
        # final DAT edge. The hold survives rearm for one more tick.
        # Type 5 includes clock_stop in bit 2, even across job boundaries.
        if i+1 in joins:
            events[r["dat"]] ^= 4
        if i in joins:
            release = r["dat_on"] + 1
            events[release] = events.get(release, 0) ^ 4
        level = 4 if i in joins else 0
        for tick, change in sorted(events.items()):
            level ^= change
            internal.append((tick, level))
    if trace is not None:
        spread = verify_changes(_recorder_edges(internal), changes, plan.get("scale", 1))
        if "scale" in plan:
            plan["phase_spread"] = spread
    return dict(shared=shared, pi=pi, pi_words=result["reads"],
                minfill=result["minfill"] if pi else None, trace_records=trace[0] if trace else 0,
                trace_changes=len(changes), jobs=decoded, internal=rows)


def parse(lines, *, guest=False):
    """Accept a complete simulation, never just a prefix of a failed run."""
    plan = trace = done = follow = None
    partition = 0
    rows, changes, arms = [], [], []
    for line in lines:
        key, *fields = line.strip().split(",")
        if key == "GUEST_PARTITION":
            check(guest and plan is None and not partition and len(fields) == 1 and int(fields[0]) > 0,
                  "invalid SD partition")
            partition = int(fields[0])
            shape(partition)
            continue
        if key == "FOLLOW_PLAN":
            check(guest and follow is None and plan is None, "unexpected continuation plan")
            mode, retained = map(int, fields)
            check(0 <= mode <= 3 and 0 <= retained <= 100, "invalid continuation setting")
            follow = dict(follow=mode, retained=retained, joins={})
            continue
        if key == "FOLLOW_JOIN":
            target, tick = map(int, fields)
            check(follow and plan and done is None and len(rows)+1 == target < plan["jobs"]
                  and target not in follow["joins"], "unexpected continuation")
            mode = follow["follow"]
            width = len(shape(partition))
            source = (target-1) % width
            check((mode == 1 and source in (1, 3, 5, 7)) or (mode == 2 and 1 <= source <= 7)
                  or (mode == 3 and source != width-1), "continuation crosses a protected cut")
            follow["joins"][target] = tick
            continue
        if not key.startswith("SD"):
            continue
        values = list(map(int, fields))
        check(done is None, "extra events after terminal")
        if key == "SDPLAN" and plan is None:
            plan = _fields(PLAN, values)
            if partition:
                check(plan["jobs"] == 40, "partition requires four ten-command windows")
                plan["partition"] = partition
            if follow is not None:
                check(plan["jobs"] == 4*len(shape(partition)),
                      "continuation study requires four complete windows")
                plan.update(follow)
            check(plan["jobs"] in (3, 11, 22, 33, 44) or partition, "invalid job count")
        elif plan is None:
            raise ValueError("missing simulation plan")
        elif key == "SDSCALE" and not rows and "scale" not in plan:
            check(plan["jobs"] in (33, 40, 44) and values == [32], "unexpected prescaler")
            plan["scale"] = values[0]
        elif key == "SDTAIL" and trace is None and not changes:
            rows.append(_fields(TAIL, values))
        elif key == "SDRAW" and rows and trace is None:
            tick, value = values
            changes.append((tick, value))
        elif key == "SDTRACE" and trace is None:
            check(len(values) == 3, "invalid recorder summary")
            trace = values
        elif key == "SDCHECK":
            arms.append(_arm(plan, rows, changes, trace, _fields(CHECK, values)))
            rows, changes, trace = [], [], None
        elif key == "SDTAIL_DONE":
            jobs, done = values
            check(jobs == plan["jobs"] and not rows and trace is None, "unfinished arm")
        else:
            raise ValueError(f"unexpected event {key}")
    check(plan and done and done > 0, "missing positive simulation terminal")
    modes = [(0, 0)] if plan["jobs"] == 3 else []
    expected = [(1, 1)] if guest else modes + [(1, 0), (1, 1)]
    check(not guest or plan["jobs"] in (22, 33, 40, 44), "guest requires two to four windows")
    check(guest or plan["jobs"] not in (33, 40, 44), "three and four windows require guest master")
    check([(a["shared"], a["pi"]) for a in arms] == expected,
          "missing direct/shared/PI control")
    return dict(plan=plan, cycles=done, arms=arms)


def compare_dat(predicted, samples):
    """Physical minus simulated intervals on each observed request, in ns."""
    residuals, span = [], []
    for name, actual in samples:
        dat = [m["dat_ns"]-p["dat_ns"] for m, p in zip(actual, predicted, strict=True)]
        gaps = [m["gap_ns"]-p["gap_ns"] for m, p in zip(actual[1:], predicted[1:])]
        residuals.extend(dat)
        span.append(dict(case=name, dat_residual_ns=dat, gap_residual_ns=gaps,
                         span_residual_ns=sum(dat)+sum(gaps)))
    return dict(dat_mae_ns=mean(map(abs, residuals)), dat_bias_ns=mean(residuals),
                dat_max_abs_ns=max(map(abs, residuals)), cases=span)


def analyze(folder, training, quiet, paired):
    runs = {}
    calibration = fit(training)
    for name in (["busy-"+str(n) for n in (0, 40, 56, 80, 160, 256, 320, 400)] +
                 ["ncr-"+str(n) for n in (3, 4, 5, 6, 7, 9)] +
                 ["hybrid-0", "hybrid-450", "hybrid-650", "hybrid-ncr5", "calibrated"]):
        runs[name] = run = parse((folder / (name+".log")).read_text().splitlines())
        key, _, val = name.partition("-")
        p = run["plan"]
        targets = dict(busy=int(val) if key == "busy" else 40, lat=3000, gap=4,
                       pi_gap=450, jobs=3, ncr=int(val) if key == "ncr" else 8)
        if key == "hybrid":
            targets["jobs"] = 11
            if val == "ncr5":
                targets["ncr"] = 5
            else:
                targets["pi_gap"] = int(val)
        if name == "calibrated":
            targets.update(jobs=22, lat=calibration["lat"], ncr=calibration["ncr"])
        check(all(p[k] == v for k, v in targets.items()), f"{name} settings disagree")
    # Match the terminal 68-sector job to the instrumented quiet interval.
    # The observed duration also contains the observer, so this is a bound.
    dense, pair = list(traces(quiet, 11)), list(traces(paired, 22))
    bounds = [jobs[-1]["release_delay_count"][1] for case, jobs in dense if case["probe"]["dense"]]
    check(bool(bounds) and bool(pair), "no usable measured traces")
    intervals = [(c["case"], jobs) for c, jobs in dense]
    a = [(c["case"], jobs[:11]) for c, jobs in pair]
    b = [(c["case"], jobs[11:]) for c, jobs in pair]
    points, busy_ticks = {}, {}
    for name, run in runs.items():
        quiet_arm, active = run["arms"][-2:]
        closed = quiet_arm["jobs"][-1]
        points[name] = dict(quiet_terminal_count=closed["status_count"],
                            above_quiet_bounds=sum(closed["status_count"] > bound for bound in bounds),
                            quiet_gap_ns=min(j["gap_ns"] for prior, j in
                                             zip(quiet_arm["jobs"], quiet_arm["jobs"][1:])
                                             if prior["sectors"] > 1),
                            active_max_collect_ticks=max(x["collect_ticks"] for x in active["jobs"]),
                            active_max_status_ticks=max(x["status_ticks"] for x in active["jobs"]),
                            active_terminal_count=active["jobs"][-1]["status_count"])
        if name.startswith("busy-"):
            busy_ticks[name] = closed["status_ticks"]
    stock = runs["hybrid-450"]["arms"][0]["jobs"]
    model = runs["calibrated"]["arms"][0]["jobs"]
    all_arms = [arm for run in runs.values() for arm in run["arms"]]
    all_jobs = [job for arm in all_arms for job in arm["jobs"]]
    gap_min = min(job["gap_ns"] for _, jobs in dense for job in jobs[1:])
    # The two contiguous modeled windows retain the same effective service.
    # Per-window residuals exclude the cross-window gap, reported separately.
    errors = dict(nominal=compare_dat(stock, intervals),
                  calibrated=compare_dat(model[:11], intervals),
                  paired_a=compare_dat(model[:11], a),
                  paired_b=compare_dat(model[11:], b),
                  paired=compare_dat(model, [(c["case"], jobs) for c, jobs in pair]))
    metrics = dict(simulations=len(runs), arms=len(all_arms), jobs=len(all_jobs),
                   checked_bytes=sum(j["sectors"]*512 for j in all_jobs),
                   pi_words=sum(x["pi_words"] for x in all_arms),
                   recorder_changes=sum(x["trace_changes"] for x in all_arms),
                   max_trace_events=max(x["trace_records"] for x in all_arms),
                   busy_40_quiet_ticks=busy_ticks["busy-40"], busy_320_quiet_ticks=busy_ticks["busy-320"],
                   max_collector_ticks=max(j["collect_ticks"] for j in all_jobs),
                   hybrid_max_pi_status_ticks=max(points["hybrid-"+str(k)]["active_max_status_ticks"]
                                                  for k in (0, 450, 650)),
                   min_observed_gap_ns=gap_min, calibrated_quiet_gap_ns=points["calibrated"]["quiet_gap_ns"],
                   quiet_min_bound_count=min(bounds), quiet_max_bound_count=max(bounds),
                   **{k+"_dat_mae_ns": v["dat_mae_ns"] for k, v in errors.items()})
    return dict(metrics=metrics, calibration=calibration, physical_quiet_bounds_count=bounds,
                points=points, residuals=errors, runs=runs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", type=Path)
    cli.add_argument("training", type=Path)
    cli.add_argument("quiet", type=Path)
    cli.add_argument("paired", type=Path)
    args = cli.parse_args()
    result = analyze(args.logs, *(json.loads(f.read_text()) for f in
                                  (args.training, args.quiet, args.paired)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
