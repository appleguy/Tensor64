"""Bound the effect of sharing CMD18 across separately retired descriptors."""
import argparse
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .publication import HYBRID, calibrate, check, paired_run, prepare, profile
else:
    from publication import HYBRID, calibrate, check, paired_run, prepare, profile


def prices(split, latencies):
    """Charge the measured DAT excess of two 128s vs one 256, by window.

    This is an extrapolation at a boundary inside a longer stream. Use only
    the seven middle cuts per window. A card can retain some or all of this
    time even when no start command is issued.
    """
    check(split["mode"] == "image_c" and split["trace_usable"] and split["timing_usable"],
          "need validated matched command controls")
    check([f["offset"] for f in split["files"]] == [4896, 7344], "unexpected file positions")
    charges = []
    for j, source in enumerate("ab"):
        costs = {}
        for size in (256, 128):
            cases = [c for c in split["cases"] if c["source"] == source and c["unit"] == size]
            check(len(cases) == 2 and all(len(c["groups"]) == 8 for c in cases), "missing repeat")
            costs[size] = mean(c["center_dat_ns"] for c in cases)
        avoid_ns = (costs[128]-costs[256])/8
        check(avoid_ns > 0, "no positive split contrast")
        # A continued first block uses the ordinary interblock spacing.
        # Its base duration is 1,080 ns shorter than a fresh start at zero latency.
        charges.extend(max(0, round(lat+(1080-avoid_ns)/20)) if 2 <= i <= 8 else 0
                       for i, lat in enumerate(latencies[11*j:11*j+11]))
    return charges


def directed(lines):
    events = [l.strip().split(",") for l in lines if l.startswith("FOLLOW_")]
    tests = [r for r in events if r[0] == "FOLLOW_TEST"]
    cancels = [r for r in events if r[0] == "FOLLOW_CANCEL"]
    count = len(tests)
    check(count in (11, 13) and ["FOLLOW_TEST_DONE", str(count)] in events, "missing directed reads")
    joins_expected = (2, 2, 1, 0, 0, 1, 2, 1, 1, 2, 0, 2, 1)
    for i, (r, joins) in enumerate(zip(tests, joins_expected[:count], strict=True)):
        crc = 4 <= i <= 6
        status = f"df0{i-4}0003" if crc else "80030003"
        one = i in (3, 10)
        stops = 1 if crc else 3 - joins - one
        check(r[1:] == [str(i), status, str(joins), str(2*stops + one), str(stops), "0"],
              f"incorrect command, data or retirement at test {i}")
    check([int(r[1]) for r in cancels] == list(range(8)) and
          all(r[2:] == ["1", "1", "0", "0"] for r in cancels), "incomplete abort checks")
    check(events[-2:] == [["FOLLOW_TIMEOUT", "ef010003", "1"], ["FOLLOW_CLEAN"]],
          "missing timeout or clean terminal")
    return dict(directed_reads=len(tests), cancellations=len(cancels), timeouts=1)


def score(folder, profile_name, config, spans, charges, mode, pct):
    name = f"{profile_name}-{mode}-{pct}"
    run = paired_run(folder, name, config, spans, bridge=False)
    plan = run["plan"]
    actual = [tuple(map(int, line.split(",")[1:])) for line in
              (folder/(name+".log")).read_text().splitlines() if line.startswith("CARRIED_LAT,")]
    calibrated = pct == "split"
    check(actual == (list(enumerate(charges)) if calibrated else []), "wrong card cost profile")
    check(plan["follow"] == mode and plan["retained"] == (0 if calibrated else pct)
          and run["summary"]["barrier"] == 0, "changed continuation policy")
    joins = plan["joins"]
    expected = ((), (2, 4, 6, 8), range(2, 9), range(1, 11))[mode]
    check(list(joins) == [i+11*w for w in range(4) for i in expected], "missed command handoff")
    for i, (job, n, lat) in enumerate(zip(run["jobs"], HYBRID*4, config["latencies"]*2, strict=True)):
        if i in joins:
            paid = charges[i%22] if calibrated else (lat*pct+50)//100
            expected_ns = n*20940+10+20*paid
        else:
            expected_ns = 22030+(n-1)*20940+20*lat
        check(abs(job["dat_ns"]-expected_ns) <= 20, f"incorrect SD service at {name} job {i}")
    run["summary"].update(joins=len(joins), reads=44-len(joins), cmd12=44-len(joins))
    return run


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("watch", type=Path)
    cli.add_argument("early", type=Path)
    cli.add_argument("split", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--prepare", action="store_true")
    args = cli.parse_args()
    split = json.loads(args.split.read_text())
    folder = args.folder
    runs, metrics = {}, {}
    if not args.prepare:
        metrics.update(directed((folder/"directed.log").read_text().splitlines()))
    for label, path, arm in (("watch", args.watch, "look"), ("early", args.early, "early")):
        data = json.loads(path.read_text())
        config = calibrate(data, arm)
        charges = prices(split, config["latencies"])
        if args.prepare:
            prepare(folder, data, arm, label+"-")
            (folder/(label+"-retained.txt")).write_text("".join(f"{i} {n}\n" for i, n in enumerate(charges)))
            continue
        spans = list(profile(data, arm))
        for mode in range(4):
            for pct in ((0,) if not mode else (0, 50, 100, "split") if mode == 2 else (0, 50, 100)):
                name = f"{label}-{mode}-{pct}"
                r = runs[name] = score(folder, label, config, spans, charges, mode, pct)
                base = runs[label+"-0-0"]
                s, b = r["summary"], base["summary"]
                r["added"] = sorted(set(r["launch_ids"])-set(base["launch_ids"]))
                r["removed"] = sorted(set(base["launch_ids"])-set(r["launch_ids"]))
                s.update(wall_saved=b["total_count"]-s["total_count"], raw_saved=b["raw_end"]-s["raw_end"],
                         exposed_pi_saved=b["exposed_pi_count"]-s["exposed_pi_count"],
                         tail_saved=b["tail_count"]-s["tail_count"])
                for k in ("wall_saved", "raw_saved", "total_count", "look_count", "exposed_pi_saved", "reads"):
                    metrics[name.replace("-", "_")+"_"+k] = s[k]
    if not args.prepare:
        print(json.dumps(dict(metrics=metrics, runs=runs), allow_nan=False))


if __name__ == "__main__":
    main()
