"""Calibrate card command costs on isolated controls and stress exact request cuts.

Serial cases supply the launch not-before schedule. The exposure of measured
overlap runs is read only for geometry verification and held-out comparisons.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from ..sc64_tail.analyze import COUNT_PER_TICK as C
from ..sc64_tail.mixed import serial_calibration
from .replay_run import run
from .replay_score import read, describe, records
from .traffic import legacy, rank, recorded_joint, Write


def card_costs(controls, jobs):
    if len(controls) != 2 or any(len(c["trace"]["jobs"]) != len(jobs) or
                                 c["trace"]["problems"] for c in controls):
        raise ValueError("missing isolated card controls")
    result = []
    for i, w in enumerate(jobs):
        dat = median(c["trace"]["jobs"][i]["dat_ns"] for c in controls)
        result.append(round((dat - 22030 - (w.sectors - 1)*20940)/20))
    return result


def joint_control(data, size):
    base = recorded_joint(data, size)
    pure = [c for c in data["cases"] if c["arm"] == f"p{size//1024}"]
    sd = [c for c in data["cases"] if c["arm"] == "s"]
    if len(pure) != 2 or any(not c["check"]["ok"] for c in pure + sd):
        raise ValueError("expected paired isolated controls")
    requests = []
    for i, r in enumerate(base.reads):
        for c in pure:
            p = c["pi"][i]
            if (p["cart"]-0x10000000, p["bytes"]) != (r.cart, r.size):
                raise ValueError("PI order changed")
        at = median(median(c["pi"][i]["start"]) - c["post_count"] for c in pure)
        requests.append(r._replace(delay=-round(at/C)))
    poll = round(median(c["first_poll"] - c["post_count"] for c in pure)/C)
    return replace(base, name=base.name+"_paced", reads=tuple(requests)), poll, card_costs(sd, base.writes)


def mixed_control(data):
    base = legacy()
    controls = [c for c in data["cases"] if c["arm"] == "serial"]
    service = serial_calibration(data)["latencies"]
    if service != card_costs(controls, base.writes):
        raise ValueError("effective service changed")
    issue = []
    for c in data["cases"]:
        items = []
        for band in c["dense"]["bands"]:
            for p in band["parts"]:
                a = data["board"]["cart_a"] - 0x10000000 + band["band"]*104448 + p["offset"]
                items.append((a, p["bytes"], (p["len_lo"] + p["launch_hi"])/2))
        if [(a, n) for a, n, _ in items] != [(r.cart, r.size) for r in base.reads]:
            raise ValueError("physical mixed geometry changed")
        if c["arm"] == "serial":
            issue.append(items)
    reqs = tuple(r._replace(delay=-round(median(seq[i][2] for seq in issue)/C))
                 for i, r in enumerate(base.reads))
    jobs = tuple(Write(w.cart, w.sectors, data["windows"][i//11]["lba"] +
                       (w.cart-data["windows"][i//11]["cart"])//512)
                 for i, w in enumerate(base.writes))
    # Begin the dense train at time zero, after TAIL, and wait through the
    # isolated dense tail before checking list status. This is a pacing input.
    poll = round(median(c["dense_count"] for c in controls)/C)
    return replace(base, name="legacy_paced", writes=jobs, reads=reqs), poll, service


def matrix(joint, mixed):
    controls = [joint_control(joint, n) for n in (65536, 16384)] + [mixed_control(mixed)]
    for base, poll, service in controls:
        yield base, poll, service
        yield replace(base, name=base.name+"_sd", reads=()), 0, service
    # Deliberately stress V6C with the smallest and largest observed effective
    # delay from the legacy serial controls. These are not 111-sector card fits.
    costs = controls[-1][-1]
    for label, value in (("low", min(costs)), ("high", max(costs))):
        for d in (288, 420):
            for s in (69, 125):
                base = rank(d, s)
                yield replace(base, name=f"{base.name}_{label}"), 0, [value]*len(base.writes)


def schedule(plan, poll, costs):
    if len(costs) != len(plan.writes) or len(costs) > 44 or any(not 1 <= n <= 100000 for n in costs):
        raise ValueError("invalid SD cost inputs")
    return "\n".join(str(x) for x in [poll, *costs])+"\n"


def observations(joint, mixed):
    """The origin for hardware comparisons is the recorded return of TAIL."""
    out = {}
    for label, data, arm in (("joint64_paced", joint, "j64"), ("joint16_paced", joint, "j16"),
                             ("legacy_paced", mixed, "overlap")):
        rows = []
        for c in data["cases"]:
            if c["arm"] != arm:
                continue
            origin = c["post_count"]
            end = c["trace"]["jobs"][-1]
            if arm != "overlap":
                first = c["pi"][0]["start"]
                last = c["pi"][-1]["finish"]
                ack = c["pi"][-1]["join_hi"]
            else:
                head = c["dense"]["bands"][0]["parts"][0]
                tail = c["dense"]["bands"][-1]["parts"][-1]
                first = [c["dense_start"] + head[k] for k in ("len_lo", "launch_hi")]
                # First clean join is an upper bound here. No completion bracket
                # of equal precision to the independent 64/16 KiB run exists.
                last = None
                ack = c["dense_start"] + tail["join_hi"]
            ticks = lambda v: (v-origin)/C
            rows.append(dict(name=c["case"], raw_ticks=list(map(ticks, end["endpoint_count"])),
                             visible_ticks=ticks(end["observed_count"]),
                             first_issue_ticks=list(map(ticks, first)),
                             last_finish_ticks=list(map(ticks, last)) if last else None,
                             join_return_ticks=ticks(ack)))
        if len(rows) != 2:
            raise ValueError("missing held-out pair")
        out[label] = rows
    return out


def score(build, studies, hardware):
    results, raw, metrics, tail = {}, {}, {}, {}
    for plan, poll, costs in studies:
        key = plan.name
        data = read(build, plan)
        actual = records((build/(key+".log")).read_text(), "RCOST", ("n", "cost"))
        if [(r["n"], r["cost"]) for r in actual] != list(enumerate(costs)):
            raise ValueError("wrong service vector")
        for x, r in zip(data["pi"], plan.reads, strict=True):
            if r.delay < 0 and x["start"] != max(-r.delay, x["before"]):
                raise ValueError("release did not match the next legal tick")
        if data["sd"][-1]["visible"] < poll:
            raise ValueError("poll happened before the supplied dense tail")
        info = describe(data)
        info["service_clocks"] = costs
        info["poll_floor"] = poll
        if key in hardware:
            lateness = [x["start"]+r.delay for x, r in zip(data["pi"], plan.reads, strict=True)]
            info.update(late_requests=sum(v > 0 for v in lateness), max_late_ticks=max(lateness))
        results[key] = info
        raw[key] = data
        for field in ("pi_done", "first_head", "final_head", "final_visible", "words", "wrong",
                      "blocked", "max_late_ticks", "late_requests", "sd_bad", "violations"):
            if field in info:
                metrics[key+"_"+field] = info[field]
    for name, obs in hardware.items():
        active, quiet = raw[name], raw[name+"_sd"]
        shifts = [a["head"]-b["head"] for a, b in zip(active["sd"], quiet["sd"], strict=True)]
        a = active["sd"][-1]
        # Report relative to the last physical recorder edge. A model write,
        # response and HEAD are different events and must not be conflated.
        residuals = [[a["ack"]-r["raw_ticks"][1], a["ack"]-r["raw_ticks"][0]] for r in obs]
        tail[name] = dict(head_shifts=shifts, final_ack_vs_recorded_edge_ticks=residuals,
                          hardware=obs)
        metrics[name+"_tail_shift_ticks"] = shifts[-1]
        metrics[name+"_max_abs_shift_ticks"] = max(map(abs, shifts))
        for i, r in enumerate(residuals):
            metrics[f"{name}_ack_vs_edge_{i}_mid"] = median(r)
    for kind in ("q4", "q6"):
        for level in ("low", "high"):
            a, b = (results[f"{kind}_s{s}_p0_w1000_s0_{level}"] for s in (69, 125))
            for k in ("first_head", "final_head", "pi_ticks", "pi_wait", "pi_done"):
                metrics[f"{kind}_{level}_extra_{k}"] = b[k]-a[k]
    return raw, dict(cases=results, matched=tail, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    j, m = (json.loads(p.read_text()) for p in (args.joint, args.mixed))
    studies = list(matrix(j, m))
    if args.run:
        def job(item):
            plan, pause, costs = item
            cost = schedule(plan, pause, costs)
            for ext, text in ((".plan", plan.manifest()), (".cost", cost)):
                p = args.build/(plan.name+ext)
                if not p.exists():
                    with p.open("x") as f:
                        f.write(text)
                elif p.read_text() != text:
                    raise ValueError("different existing input")
            return run(args.build, plan, cost)
        with ThreadPoolExecutor(max_workers=2) as pool:
            done = list(pool.map(job, studies))
        if not all(done):
            raise RuntimeError("incomplete mixed profile")
    else:
        raw, summary = score(args.build, studies, observations(j, m))
        args.out.mkdir(parents=True, exist_ok=True)
        for name, value in (("events", raw), ("summary", summary)):
            with (args.out/(name+".json")).open("x") as f:
                json.dump(value, f, separators=(",", ":"))
                f.write("\n")
