"""Predict the publication boundary from a separate, undelayed Type 5 run."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

if __package__:
    from .analyze_guest import C, HYBRID, check, decode, profile
else:
    from analyze_guest import C, HYBRID, check, decode, profile


THRESHOLDS = {"early": 0, "before": 3750000, "after": 4218750}


def calibrate(control):
    """Estimate effective service at each position, without reading the test cases."""
    check(control["timing_usable"] and control["trace_usable"] and control["mode"] == "image_c",
          "need a measured active control with an aligned SD trace")
    traces = [c["trace"]["jobs"] for c in control["cases"] if c["watch"]["on"]]
    check(len(traces) == 4 and all([j["job"] for j in tr] == list(range(22)) for tr in traces),
          "incomplete undelayed control")
    latencies = [round(median(t[j]["dat_ns"]-22030-(n-1)*20940 for t in traces)/20)
                 for j, n in enumerate(HYBRID*2)]
    check(all(0 < x <= 100000 for x in latencies), "invalid card service profile")
    turns, work, poll = [], [], []
    for c in control["cases"]:
        if c["arm"] != "look":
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
        work.append(unassigned/(56+extra)-turn)
        poll.append(c["observe_count"]/len(polls)/C-217.5)
    args = dict(turn=round(mean(turns)), work=round(mean(work)), poll=round(mean(poll)))
    check(min(args.values()) >= 0, "negative guest service estimate")
    return dict(latencies=latencies, **args)


def prepare(folder, control):
    config = calibrate(control)
    spans = list(profile(control, "look"))
    (folder/"active.txt").write_text("".join(f"{i} {c} {g}\n" for i, c, g in spans))
    (folder/"service.txt").write_text("".join(f"{i} {n}\n" for i, n in enumerate(config["latencies"])))
    args = " ".join(f"+{k.upper()}={config[k]}" for k in ("turn", "work", "poll"))
    (folder/"timing.txt").write_text(args+"\n")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    control = json.loads(args.control.read_text())
    if args.prepare:
        prepare(args.folder, control)
    else:
        print(json.dumps(sweep(args.folder, control), allow_nan=False))


if __name__ == "__main__":
    main()
