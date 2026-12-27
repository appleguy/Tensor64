"""Predict the publication boundary from a separate, undelayed Type 5 run."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

if __package__:
    from .analyze_guest import C, HYBRID, check, compare, compare_raw, decode, profile
else:
    from analyze_guest import C, HYBRID, check, compare, compare_raw, decode, profile


THRESHOLDS = {"early": 0, "before": 3750000, "after": 4218750}


def calibrate(control, arm="look"):
    """Estimate effective service at each position, without reading the test cases."""
    return dict(latencies=card_service(control, arm), **host_costs(control, arm))


def card_service(control, arm, windows=2):
    check(control["timing_usable"] and control["trace_usable"] and control["mode"] == "image_c",
          "need a measured active control with an aligned SD trace")
    traces = [c["trace"]["jobs"] for c in control["cases"] if c["watch"]["on"]
              and (arm == "look" or c["arm"] == arm)]
    check(len(traces) == (4 if arm == "look" else 2)
          and all([j["job"] for j in tr] == list(range(windows*11)) for tr in traces),
          "incomplete undelayed control")
    latencies = [round(median(t[j]["dat_ns"]-22030-(n-1)*20940 for t in traces)/20)
                 for j, n in enumerate(HYBRID*windows)]
    check(all(0 < x <= 100000 for x in latencies), "invalid card service profile")
    return latencies


def host_costs(control, arm, windows=2):
    check(control["timing_usable"] and control["mode"] == "image_c", "need measured host spans")
    turns, work, poll = [], [], []
    for c in control["cases"]:
        if c["arm"] != arm:
            continue
        polls = c["poll_spans"]
        # In a string of idle reads the inter-read interval consists of an
        # outer dispatch and 50 us of deliberate wait. Fit the median turn.
        idle = sum(p["reason"] == "idle" for p in polls)
        turn = median(b["lo"]-a["hi"] for a, b in zip(polls, polls[1:])
                      if a["reason"] == b["reason"] == "idle")/C - 5000
        # A plain pin read takes 217-218 system ticks in the chip bench.
        # Active dispatch cost absorbs unmarked loop and nested PI control.
        # Count a split's extra turn only for a synchronous first fragment.
        plain = [p for p in c["transfers"] if "nested_band" not in p]
        extra = sum(p["index"] == q["index"] for p, q in zip(plain, plain[1:]))
        nested = c["exposed_pi_count"] - sum(p["end"]-p["start"] for p in plain)
        unassigned = (c["unmarked_count"]+nested)/C - idle*(5000+turn)
        turns.append(turn)
        work.append(unassigned/(28*windows+extra)-turn)
        poll.append(c["observe_count"]/len(polls)/C-217.5)
    args = dict(turn=round(mean(turns)), work=round(mean(work)), poll=round(mean(poll)))
    check(min(args.values()) >= 0, "negative guest service estimate")
    return args


def prepare(folder, control, arm="look", prefix="", *, config=None):
    if config is None:
        config = calibrate(control, arm)
    spans = list(profile(control, arm))
    (folder/(prefix+"active.txt")).write_text("".join(f"{i} {c} {g}\n" for i, c, g in spans))
    (folder/(prefix+"service.txt")).write_text("".join(f"{i} {n}\n" for i, n in enumerate(config["latencies"])))
    args = " ".join(f"+{k.upper()}={config[k]}" for k in ("turn", "work", "poll"))
    (folder/(prefix+"timing.txt")).write_text(args+"\n")
    print(args)


def sweep(folder, control):
    config = calibrate(control)
    spans = list(profile(control, "look"))
    runs, metrics = {}, {}
    for service in ("fixed", "indexed"):
        for label, target in THRESHOLDS.items():
            name = service+"-"+label
            lines = (folder/(name+".log")).read_text().splitlines()
            actual = [tuple(map(int, l.split(",")[1:])) for l in lines if l.startswith("GUEST_LAT,")]
            check(actual == (list(enumerate(config["latencies"])) if service == "indexed" else []),
                  "different card service")
            check([l for l in lines if l.startswith("GUEST_WORK,")] == ["GUEST_WORK,"+str(config["work"])],
                  "changed dispatch cost")
            run = runs[name] = decode(lines, spans)
            poll, = [int(l.split(",")[3]) for l in lines if l.startswith("GW_PLAN,")]
            check(run["look"] and run["delay"]*C == target and run["turn"] == config["turn"]
                  and poll == config["poll"] and run["plan"]["pi_gap"] == 450,
                  "incorrect policy or timing")
            delays = config["latencies"] if service == "indexed" else [17508]*22
            for row, latency, n in zip(run["jobs"], delays, HYBRID*2, strict=True):
                expected_ns = 22030+(n-1)*20940+20*latency
                check(abs(row["dat_ns"]-expected_ns) <= 20, "card profile not applied")
            sd = run["summary"]
            base = runs[service+"-early"]["summary"]
            sd.update(wall_shift=sd["total_count"]-base["total_count"],
                      raw_shift=sd["raw_end"]-base["raw_end"],
                      release_overshoot=sd["tail_pub"]-target if target else 0,
                      release_band=run["publications"][2]["band"])
            metrics.update({name.replace("-", "_")+"_"+k: v for k, v in sd.items()})
    return dict(input_settings=config, metrics=metrics, runs=runs)


def paired_run(folder, name, config, spans, *, bridge, tile=0):
    lines = (folder/(name+".log")).read_text().splitlines()
    check(("GUEST_BRIDGE,1" in lines) == bridge, "wrong bridge policy")
    actual = [tuple(map(int, l.split(",")[1:])) for l in lines if l.startswith("GUEST_LAT,")]
    check(actual == list(enumerate(config["latencies"])), "different SD model")
    check("GUEST_WORK,"+str(config["work"]) in lines and
          f'GW_PLAN,1,5000,{config["poll"]},{config["turn"]},0' in lines, "changed host costs")
    run = decode(lines, spans)
    check(run["plan"]["pi_gap"] == 450 and run["summary"].get("tile", 0) == tile,
          "wrong PI gap or probe timing")
    return run


def bridge_sweep(folder, control, early):
    """Both undelayed profiles are fixed before comparison to the carry guest."""
    runs, metrics = {}, {}
    for label, corpus, arm in (("watch", control, "look"), ("early", early, "early")):
        config = calibrate(corpus, arm)
        spans = list(profile(corpus, arm))
        for mode in ("within", "bridge"):
            name = label+"-"+mode
            run = runs[name] = paired_run(folder, name, config, spans, bridge=mode == "bridge")
            base = runs[label+"-within"]
            sd = run["summary"]
            # For the carried PI, the destination becomes usable at the join.
            first = run["transfers"][37]
            ready = max(sd["a_end"], first["end"])
            run["added"] = sorted(set(run["launch_ids"])-set(base["launch_ids"]))
            run["removed"] = sorted(set(base["launch_ids"])-set(run["launch_ids"]))
            sd.update(b_first_ready=ready, hit=int(28 in run["launch_ids"]),
                      ready_saved=base["summary"].get("b_first_ready", ready)-ready,
                      wall_saved=base["summary"]["total_count"]-sd["total_count"],
                      b2_observed=run["jobs"][12]["observed"], b2_visible=run["jobs"][12]["visible"])
            metrics.update({name.replace("-", "_")+"_"+k: v for k, v in sd.items()})
    return dict(metrics=metrics, runs=runs)


def mid_sweep(folder, control, early):
    """Score the requested tile against the no-probe control. Keep other tiles separate."""
    runs, metrics, sensitivity = {}, {}, {}
    for label, corpus, arm in (("fresh", control, "bridge"), ("prior", early, "early")):
        config = calibrate(corpus, arm)
        spans = list(profile(corpus, arm))
        for tile in (0, 6, 1, 3, 9, 12, 18):
            name = label+"-"+{0: "bridge", 6: "mid"}.get(tile, f"tile{tile}")
            run = paired_run(folder, f"{label}-tile{tile}", config, spans, bridge=True, tile=tile)
            (runs if tile in (0, 6) else sensitivity)[name] = run
            base = runs[label+"-bridge"]
            run["added"] = sorted(set(run["launch_ids"])-set(base["launch_ids"]))
            run["removed"] = sorted(set(base["launch_ids"])-set(run["launch_ids"]))
            sd = run["summary"]
            ready = max(sd["a_end"], run["transfers"][37]["end"])
            job = run["jobs"][14]
            check(run["transfers"][37]["index"] == 28 and job["job"] == 14,
                  "invalid delivery or observation order")
            sd.update(b_first_ready=ready, b4_raw=job["raw_close"], b4_observed=job["observed"],
                      carried_34=int(34 in run["launch_ids"]),
                      wall_saved=base["summary"]["total_count"]-sd["total_count"])
            metrics.update({name.replace("-", "_")+"_"+k: v for k, v in sd.items()})
    return dict(metrics=metrics, runs=runs, sensitivity=sensitivity)


def quad_sweep(folder, control, early):
    """Repeat active A/B twice, retaining all release decisions and pin data."""
    runs, metrics = {}, {}
    for label, corpus, arm in (("watch", control, "look"), ("early", early, "early")):
        config = calibrate(corpus, arm)
        spans = list(profile(corpus, arm))
        for mode in ("pair", "chain"):
            name = label+"-"+mode
            run = runs[name] = paired_run(folder, name, config, spans, bridge=False)
            base = runs[label+"-pair"]
            sd = run["summary"]
            check(sd["barrier"] == (mode == "pair"), "changed pair barrier")
            check(all(abs(r["dat_ns"]-(22030+(n-1)*20940+20*lat)) <= 20
                      for r, n, lat in zip(run["jobs"], HYBRID*4, config["latencies"]*2, strict=True)),
                  "changed repeated card service")
            run["added"] = sorted(set(run["launch_ids"])-set(base["launch_ids"]))
            run["removed"] = sorted(set(base["launch_ids"])-set(run["launch_ids"]))
            sd.update(wall_saved=base["summary"]["total_count"]-sd["total_count"],
                      raw_saved=base["summary"]["raw_end"]-sd["raw_end"],
                      c_pub_earlier=base["summary"]["c_pub"]-sd["c_pub"],
                      c_ready_earlier=base["summary"]["c_first_ready"]-sd["c_first_ready"])
            metrics.update({name.replace("-", "_")+"_"+k: v for k, v in sd.items()})
    return dict(metrics=metrics, runs=runs)


def slow_contrasts(run, base, cases, controls):
    """Compare the same two recorder-on policies in each counterbalanced block."""
    rows = []
    for block in (0, 1):
        case, = [c for c in cases if c["block"] == block]
        ref, = [c for c in controls if c["block"] == block]
        both = (ref, case)
        check(all(c["watch"]["on"] and c["trace"]["tick_ns"] == 320 and
                  len(c["trace"]["jobs"]) == 44 for c in both), "wrong slow trace pairing")
        step = {}
        for j, key in ((10, "a11"), (21, "b11"), (22, "c1"), (32, "c11"),
                       (33, "d1"), (43, "d11")):
            r, s = [c["trace"]["jobs"][j] for c in both]
            a, b = r["endpoint_count"]
            x, y = s["endpoint_count"]
            pred = base["jobs"][j]["raw_close"] - run["jobs"][j]["raw_close"]
            obs = r["observed_count"] - s["observed_count"]
            step[key] = dict(advance=[a-y, b-x], predicted=pred, residual=[a-y-pred, b-x-pred],
                             observed_advance=obs, extra_poll_lag=[a-y-obs, b-x-obs])
        for j, key in ((11, "a11_b1"), (22, "b11_c1"), (33, "c11_d1")):
            r, s = [c["trace"]["jobs"][j]["gap_ns"] for c in both]
            pred = base["jobs"][j]["gap_ns"] - run["jobs"][j]["gap_ns"]
            # Each interval can be one full prescaler tick above or below the reading.
            step[key] = dict(pair_ns=r, active_ns=s, saved_ns=[r-s-640, r-s+640],
                             predicted_ns=pred, residual_ns=[r-s-pred-640, r-s-pred+640])
        rows.append(dict(block=block, case=case["case"], control=ref["case"], **step))
    return rows


def score(prediction, measured):
    """Compare each frozen pair and retain the predictions and the signed residuals."""
    quad = "watch-chain" in prediction["runs"]
    slow = quad and prediction["runs"]["watch-chain"]["summary"].get("tick_ns") == 320
    check(measured["mode"] == "image_c" and measured["timing_usable"], "physical run required")
    if slow:
        check(measured["trace_usable"] and [c["case"] for c in measured["cases"]] ==
              ["pair0", "chain1", "chain2", "pair3", "pair4", "chain5", "chain6", "pair7"],
              "missing four-window recorder controls")
        on = [c for c in measured["cases"] if c["watch"]["on"]]
        columns = ("total_count", "d_last_head", "b_end", "c_pub", "c_first_head",
                   "c_first_ready", "c_end", "tail_count")
        summary = {label: {k: mean(c[k] for c in on if c["arm"] == label) for k in columns}
                   for label in ("pair", "chain")}
        measured = dict(measured, cases=on, summary=summary)
    elif quad:
        check([c["case"] for c in measured["cases"]] == ["pair0", "chain1", "chain2", "pair3"],
              "missing pair and chain controls")
    else:
        check(measured["trace_usable"], "need usable raw SD timing")
    result, metrics = {}, {}
    for name, run in prediction["runs"].items():
        series, arm = name.split("-")
        cases = [c for c in measured["cases"] if c["arm"] == arm]
        rows = result[name] = compare(run, cases)
        if not quad or slow:
            rows["traces"] = compare_raw(run, measured, arm)
        rows["delta"]["b_first_ready"] = mean(c["b_first_ready"] for c in cases) - (
            run["summary"].get("b_first_ready", run["transfers"][37]["end"]))
        if not quad:
            rows["delta"]["b6_b7_ns"] = mean(c["handoff"]["b6_b7_ns"] for c in cases)-run["summary"]["b6_b7_ns"]
        reference = ("pair" if quad else "bridge" if series in ("fresh", "prior") else
                     "within" if series in ("early", "watch") else "early")
        base = prediction["runs"][series+"-"+reference]["summary"]
        delta = rows["delta"]
        delta["wall_shift"] = (measured["summary"][arm]["total_count"]-measured["summary"][reference]["total_count"]
                               - (run["summary"]["total_count"]-base["total_count"]))
        head = "d_last_head" if quad else "b_last_head"
        delta["head_shift"] = (measured["summary"][arm][head]-measured["summary"][reference][head]
                               - (run["summary"][head]-base[head]))
        if quad:
            delta["saving"] = -delta["wall_shift"]
            delta["head_mae"] = rows["head_mae"]
            if slow and arm == "chain":
                rows["blocks"] = slow_contrasts(
                    run, prediction["runs"][series+"-pair"], cases,
                    [c for c in measured["cases"] if c["arm"] == "pair"])
                for key in ("a11", "b11", "c1", "c11", "d1", "d11"):
                    for i, side in enumerate(("lo", "hi")):
                        delta[key+"_advance_"+side] = mean(b[key]["residual"][i] for b in rows["blocks"])
            for field in ("b_end", "c_pub", "c_first_head", "c_first_ready", "c_end", "tail_count"):
                delta[field+"_shift"] = (measured["summary"][arm][field]-measured["summary"][reference][field]
                                        - (run["summary"][field]-base[field]))
        metrics.update({name.replace("-", "_")+"_residual_"+k: v for k, v in delta.items()})
    return dict(metrics=metrics, residuals=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prepare", action="store_true")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--bridge", type=Path, help="paired carry study, also takes early-control JSON")
    options.add_argument("--mid", type=Path, help="mid-band probe, also takes early-control JSON")
    options.add_argument("--quad", type=Path, help="repeat AB twice with or without a pair barrier")
    options.add_argument("--score", type=Path, help="score a saved prediction against measured JSON")
    args = parser.parse_args()
    control = json.loads(args.control.read_text())
    if args.score:
        print(json.dumps(score(control, json.loads(args.score.read_text())), allow_nan=False))
    elif args.mid:
        early = json.loads(args.mid.read_text())
        if args.prepare:
            prepare(args.folder, control, arm="bridge", prefix="fresh-")
            prepare(args.folder, early, arm="early", prefix="prior-")
        else:
            print(json.dumps(mid_sweep(args.folder, control, early), allow_nan=False))
    elif args.bridge or args.quad:
        early = json.loads((args.bridge or args.quad).read_text())
        if args.prepare:
            prepare(args.folder, control, prefix="watch-")
            prepare(args.folder, early, arm="early", prefix="early-")
        else:
            study = quad_sweep if args.quad else bridge_sweep
            print(json.dumps(study(args.folder, control, early), allow_nan=False))
    elif args.prepare:
        prepare(args.folder, control)
    else:
        print(json.dumps(sweep(args.folder, control), allow_nan=False))


if __name__ == "__main__":
    main()
