"""Read directed, synthetic SD DAT timing interventions from the pin bench."""
import argparse
import json
from pathlib import Path
from .run import read_log
from .replay_score import records

FIELDS = "case mode gap extra_ps split_ps status head bad_retired bad_total joins commands stops transitions".split()


def parse(text, mode):
    if (text.splitlines().count("DATRETURN_OK") != 1 or "%Error" in text
            or any(line.startswith(("FAIL", "MODEL fifo overflow")) for line in text.splitlines())):
        raise ValueError("incomplete DAT intervention")
    rows = []
    for line in text.splitlines():
        if not line.startswith("DATRETURN,"):
            continue
        row = dict(zip(FIELDS, line.split(",")[1:], strict=True))
        r = {k: int(v, 16 if k == "status" else 10) for k, v in row.items()}
        value = r["status"]
        if (r["mode"] != mode or r["case"] != len(rows) or r["head"] != (value>>16 & 63)
                or r["bad_retired"] or r["head"] > 2 or value & 63 != 2
                or (r["extra_ps"] > 0) != (r["transitions"] > 0)
                or r["commands"] != 2*r["stops"] or (not mode and r["joins"])):
            raise ValueError(("unsafe or mismatched timing case", r))
        success = r["head"] == 2
        if success:
            if (r["bad_total"] or value != 0x80020002 or
                    r["joins"] != int(mode == 4) or r["stops"] + r["joins"] != 2):
                raise ValueError(("false success", r))
        elif not (value & (1<<30)):
            raise ValueError(("missing sticky fault", r))
        r["error"] = int(bool(value & (1<<30)))
        r["timeout"] = int(bool(value & (1<<29)))
        r["bad"] = int(bool(value & (1<<28)))
        r["ps"] = 8000+r["extra_ps"]
        r["status"] = f"{value:08x}"
        rows.append(r)
    if len(rows) != 16:
        raise ValueError("missing delay arms")
    return rows


def edge_window(text, rows):
    data = records(text, "DATAEDGE", ("case tick ck rising stop hold preserve card_state "
                   "card_index raw pins sample state count left write byte head bad").split())
    if not data:
        return {}
    first = records(text, "EDGEFAIL", ("case index expected dq tick").split())
    writes = records(text, "EDGEWRITE", ("case halfwords mismatched first_bad").split())
    for case, w in zip(rows, writes, strict=True):
        i = case["case"]
        if w["case"] != i or [r["tick"] for r in data if r["case"] == i] != list(range(96)):
            raise ValueError("missing capture edges")
        if case["head"] == 2 and (w["halfwords"] != 111*256 or w["mismatched"]):
            raise ValueError("corrupt second job retired")
        bad = [r["index"] for r in first if r["case"] == i]
        if bad != ([w["first_bad"]] if w["mismatched"] else []):
            raise ValueError("incorrect mismatched write")
    return dict(data=data, first=first, writes=writes)


def clock_stops(text, rows):
    clocks = records(text, "DATCLOCK", ("case", "off", "next"))
    expected = [dict(case=r["case"], off=0, next=mode) for r in rows for mode in (r["mode"], 3)]
    if not expected or clocks != expected:
        raise ValueError("expected stopped SD clock before retry and restore")
    return clocks


def retries(build, stop_first=False):
    runs = {}
    metrics = {"attempts": 0, "unretired_exposed": 0, "wrong_accepted": 0}
    for mode in (3, 2):
        for name, hint in (("off", 0), ("on", 4)):
            key = f"{name}{mode}"
            text = read_log(build/(key+".log"), "DATRETURN_OK")
            source = parse(text, hint)
            cases = [x for x in source if x["error"]]
            rows = records(text, "DATRETRY", ("case mode kept count retried error bad_retired bad_all "
                                             "commands stops readback bad_pi ticks delay_ps").split())
            if not cases:
                raise ValueError("missing retry stimulus")
            runs[key] = dict(source=source, retry=rows)
            if stop_first:
                clocks = clock_stops(text, rows)
                runs[key]["clocks"] = clocks
                metrics[key+"_stops_before_change"] = len(clocks)
            elif "DATCLOCK," in text:
                raise ValueError("clock stops recorded, select --stop-first")

            phases = records(text, "PHASE", ("sample", "mode", "period_ns", "age_ns"))
            if phases:
                initial = [r for r in phases if r["sample"] < 100]
                suffix = [r for r in phases if r["sample"] >= 100]
                if ([r["sample"] for r in initial] != list(range(16))
                        or [r["sample"]-100 for r in suffix] != [r["case"] for r in rows]
                        or any(r["mode"] != 3 or r["period_ns"] != 20 for r in initial)
                        or any(r["mode"] != mode or r["period_ns"] != (40 if mode == 2 else 20)
                               for r in suffix)):
                    raise ValueError("unexpected receive phase")
                runs[key]["phases"] = phases
                for label, group in (("main", initial), ("retry", suffix)):
                    age, = {r["age_ns"] for r in group}
                    metrics[key+"_"+label+"_age_ns"] = age
            for old, r in zip(cases, rows, strict=True):
                if (old["case"] != r["case"] or mode != r["mode"] or old["head"] != r["kept"]
                        or old["extra_ps"] != r["delay_ps"] or r["kept"] + r["count"] != 2
                        or r["retried"] > r["count"] or r["commands"] != 2*r["stops"]
                        or r["error"] != (r["retried"] != r["count"])
                        or r["readback"] != (0 if r["error"] else 56832)
                        or r["bad_pi"] or r["bad_retired"]):
                    raise ValueError(("unsafe or mismatched retry", old, r))
                metrics["attempts"] += 1
                metrics["unretired_exposed"] += int(r["error"] and r["readback"])
                metrics["wrong_accepted"] += r["bad_retired"]+r["bad_pi"]
            metrics[key+"_ok"] = sum(not r["error"] for r in rows)
            metrics[key+"_faults"] = sum(r["error"] for r in rows)
    # BUSY can deassert between two software observations. Count transitions
    # until the observation, but do not use that count as a stimulus ID.
    changes = []
    for name in ("off", "on"):
        for a, b in zip(runs[name+"2"]["source"], runs[name+"3"]["source"], strict=True):
            if any(a[k] != b[k] for k in a if k != "transitions"):
                raise ValueError(("different primary response before retry", a, b))
            changes.append(abs(a["transitions"]-b["transitions"]))
    metrics.update(transition_count_changes=sum(x != 0 for x in changes),
                   max_transition_count_delta=max(changes))
    return dict(runs=runs, metrics=metrics)


def handoff_samples(text):
    phases = records(text, "PHASE", ("sample", "mode", "period_ns", "age_ns"))
    expected = [dict(sample=i, mode=2, period_ns=40, age_ns=(30, 20, 20)[i%3])
                for i in range(64*3)]
    if phases != expected:
        raise ValueError("expected distinct shared, locked MCU and private-list phases")
    return phases


def safe25(build):
    from ..sc64_tail.recovery import verify
    raw = read_log(build/"safe25.log", "SAFE_CLEAN,64")
    if "%Error" in raw or "FAIL" in raw or raw.splitlines().count("SAFE_CLEAN,64") != 1:
        raise ValueError("failed recovery at 25 MHz")
    report = verify(raw.splitlines())
    phases = handoff_samples(raw)
    report["phases"] = phases
    report["metrics"].update(shared_age_ns=phases[0]["age_ns"], mcu_age_ns=phases[1]["age_ns"],
                             unshared_age_ns=phases[2]["age_ns"], samples=len(phases))
    return report


def phase25(text, rows, edges):
    """Verify a direct 25 MHz run with the same delayed card on each arm."""
    grid = [(0, 0), (6000, 0), (11999, 0), (12001, 0),
            (12338, 0), (21999, 0), (22001, 0), (11338, 1000)]
    phases = records(text, "PHASE", ("sample", "mode", "period_ns", "age_ns"))
    if len(rows) != 16 or not edges or [p["sample"] for p in phases] != list(range(16)):
        raise ValueError("missing 25 MHz observations")
    for i, (p, r) in enumerate(zip(phases, rows, strict=True)):
        if (p["mode"] != 2 or p["period_ns"] != 40 or p["age_ns"] not in (20, 30)
                or r["gap"] != (4 if i < 8 else 0)
                or (r["extra_ps"], r["split_ps"]) != grid[i % 8]):
            raise ValueError(("unexpected 25 MHz intervention", p, r))
    age, = {r["age_ns"] for r in phases}
    edges["phases"] = phases
    return age


def compare(build, timing, rx25=False):
    scenarios = []
    capture = {}
    ages = set()
    for name, mode in (("off", 0), ("on", 4)):
        text = read_log(build/(name+".log"), "DATRETURN_OK")
        scenarios.append(parse(text, mode))
        capture[name] = edge_window(text, scenarios[-1])
        if rx25:
            ages.add(phase25(text, scenarios[-1], capture[name]))
        elif any(row["mode"] != 3 for row in records(
                text, "PHASE", ("sample", "mode", "period_ns", "age_ns"))):
            raise ValueError("unexpected primary clock, use --rx25 for the 25 MHz grid")
    both = [r for scenario in scenarios for r in scenario]
    for x, y in zip(*scenarios, strict=True):
        if any(x[k] != y[k] for k in ("case", "gap", "extra_ps", "split_ps")):
            raise ValueError("different schedules")
    pins = timing["builds"]["full-chain"]["groups"]
    clk = round(1000*pins["sd_clk_data"]["maximum"]["delay"])
    setup = round(1000*pins["sd_dat_input"]["maximum"]["delay"])
    metrics = dict(cases=len(both), rejections=sum(r["error"] for r in both),
                   unsafe_bytes=sum(r["bad_retired"] for r in both),
                   timeouts=sum(r["timeout"] for r in both),
                   uniform_rejections=sum(r["error"] for r in both if not r["split_ps"]),
                   differing=sum(a["head"] != b["head"] for a, b in zip(*scenarios)),
                   residue_ps=20000-clk-setup-14000,
                   reference_clk_ps=clk, reference_setup_ps=setup)
    if rx25:
        age, = ages
        metrics.update(clock_mhz=25, sample_ns=age, residue_ps=age*1000-clk-setup-14000)
    if capture["on"] or capture["off"]:
        for name, rows in zip(("off", "on"), scenarios, strict=True):
            if not capture[name]:
                raise ValueError("missing paired timing captures")
            for gap in (0, 4):
                group = [x for x in rows if x["gap"] == gap and x["split_ps"] == 0]
                for rejected in (0, 1):
                    times = [x["ps"] for x in group if x["error"] == rejected]
                    if times:
                        key = "min_rejected" if rejected else "max_ok"
                        metrics[f"{name}_{gap}_{key}_ps"] = min(times) if rejected else max(times)
    return dict(cases=both, capture=capture, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("timing", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--retry", action="store_true")
    action.add_argument("--rx25", action="store_true")
    action.add_argument("--safe25", action="store_true")
    parser.add_argument("--stop-first", action="store_true")
    args = parser.parse_args()
    if args.stop_first and not args.retry:
        parser.error("--stop-first requires --retry")
    if args.safe25:
        result = safe25(args.build)
    elif args.retry:
        result = retries(args.build, args.stop_first)
    else:
        result = compare(args.build, json.loads(args.timing.read_text()), args.rx25)
    print(json.dumps(result, indent=2))
