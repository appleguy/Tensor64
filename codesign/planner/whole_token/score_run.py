#!/usr/bin/env python3
"""Score finished serial receipts against forecasts frozen before capture."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import fcntl
import json
from math import isfinite
import os
from pathlib import Path
import re
from statistics import mean
import tempfile

GROUNDING = Path(__file__).resolve().parents[4] / "work" / "grounding"
QUEUE_RESULTS = Path("/Volumes/sNVM/Runtime/t64-console-queue/results.tsv")
QUEUE_RUNS = Path("/Volumes/NVM/T64-build")
COUNT_PER_MS = 46_875
COUNTERS = ("busy", "gap", "card", "landing", "wait", "step")
QUEUE_COUNTS = ("cards", "packets", "late", "irqs", "kicks")
LABELS = dict(wall="token", busy="PI busy", gap="PI gap", card="card wait",
              landing="landing wait", wait="CPU wait", step="queue step",
              cpu="CPU", dense="dense", experts="experts", output="output")
PHASES = dict(dense=range(1, 5), experts=range(5, 9), output=range(9, 11))
# Match the exact counter semantics used by grounding/ledger/adapters.py.
CAUSES = {
    ("pi", "service", "guest_queue_busy"): "busy",
    ("pi", "wait", "guest_queue_gap"): "gap",
    ("sd", "wait", "guest_card_wait"): "card",
    ("rdram", "wait", "guest_landing_wait"): "landing",
    ("cpu", "wait", "guest_queue_empty"): "wait",
    ("cpu", "work", "guest_queue_step"): "step",
    ("cpu", "work", "cpu_busy"): "cpu",
}
SUMMARY = re.compile(r"\b(TB[A-Z0-9]{2}),(PHASE|OP|WAVEQ|WAVE|CPU|IDS|REPLY|END),([^\s]+)")
DECODE = re.compile(r"^T \d+ (\d+) \d+ [0-9a-fA-F]+ ([\d.]+)$", re.M)
OLD_COLUMNS = ("run", "build", "started_utc", "prompt", "status", "first_ms", "later_mean_ms",
           "later_count", "steady_ms", "reply_ms", "cpu_ms", "tokens_json", "forecast", "errors_ms_json")
COLUMNS = (*OLD_COLUMNS, "timing_version")


TIMING_ROW = re.compile(r"^SC64,TIMING,version=([a-z0-9-]+)([^\r\n]*)$", re.M)
LEGACY_EMULATOR = re.compile(r"^(?:SC64,(?:AT|STOP),|GROUPF,LIST,)", re.M)


def timing_version(text):
    """None denotes console data; old emulator logs carry SC64 diagnostics."""
    versions = {(name, details if name == "custom" else "")
                for name, details in TIMING_ROW.findall(text)}
    if len(versions) > 1:
        raise ValueError("log contains conflicting emulator timing versions")
    if versions:
        name, details = next(iter(versions))
        return name + details
    return "old" if LEGACY_EMULATOR.search(text) else None


def check_timing_versions(left, right):
    if left and right and left != right:
        raise ValueError(f"incompatible emulator timing versions: {left} versus {right}")


# Emulator versions that passed the five-build console mark, and what that mark
# does not cover (work/grounding/events/ATTN-PRICES.md).
RANKING_VERSIONS = {"console-port16-flush-1", "console-2", "console-3", "console-3b"}
# Largest first-token error seen so far: 10.5 ms between layouts, 11.6 ms for a
# change that overlaps CPU and RSP work at identical addresses.
CONSOLE_DECIDES_MS = 12.0
# console-3 over nine build pairs: largest 8.4 (work/general-model/window/Q6-CONSOLE-SCORE.md).
CONSOLE_DECIDES_BY_VERSION = {"console-3": 9.0, "console-3b": 9.0}
CARD_MHZ = re.compile(r"\bcard_mhz=(\d+)")


def card_mhz(text):
    """The card clock named on the timing row, or None when the log omits it."""
    found = {int(mhz) for _, details in TIMING_ROW.findall(text) for mhz in CARD_MHZ.findall(details)}
    if len(found) > 1:
        raise ValueError("log contains conflicting card clocks")
    return next(iter(found), None)


# A step that grows by more than this in the emulator needs a reason before the
# build goes to the console. Equal code repeats to well under 1 ms.
SLOWER_MS = 1.0


def compare_emulated(new_text, old_text, *, clocks=(None, None), handover=False):
    """Differences between two emulated builds, refusing what the emulator cannot rank.

    With handover, any one emulator version serves, because the question is only
    which steps grew. The result is a list of steps to explain, not a forecast.
    """
    versions = [timing_version(text) for text in (new_text, old_text)]
    if None in versions:
        raise ValueError("a build comparison needs two emulator logs, not a console log")
    check_timing_versions(*versions)
    if not handover and versions[0] not in RANKING_VERSIONS:
        raise ValueError(f"emulator version {versions[0]} has not passed the console mark for ranking builds")
    mhz = []
    for text, given in zip((new_text, old_text), clocks):
        logged = card_mhz(text)
        if logged and given and logged != given:
            raise ValueError(f"card clock {given} MHz was given but the log says {logged} MHz")
        mhz.append(logged or given)
    if None in mhz:
        raise ValueError("card clock unknown, name both with --card-mhz")
    if mhz[0] != mhz[1]:
        raise ValueError(f"card clocks differ ({mhz[0]} and {mhz[1]} MHz), the console decides")
    runs = [receipt(text) for text in (new_text, old_text)]
    if not all(run["complete"] for run in runs):
        raise ValueError("both runs must be complete")
    if runs[0]["prompt"] is None or runs[0]["prompt"] != runs[1]["prompt"]:
        raise ValueError("the runs need the same known prompt and routes")
    if runs[0]["steps"] != runs[1]["steps"]:
        raise ValueError("the replies have different lengths")
    new, old = (run["tokens"] for run in runs)
    if any("wall" not in tokens.get(1, {}) for tokens in (new, old)):
        raise ValueError("a run has no first-token time")
    if handover:
        return handover_lines(new, old, versions[0], mhz[0])
    lines = [f"Emulator {versions[0]}, {mhz[0]} MHz card. Differences only, new minus old, in ms"]

    def line(name, difference):
        unsettled = abs(difference) < CONSOLE_DECIDES_BY_VERSION.get(versions[0], CONSOLE_DECIDES_MS)
        lines.append(f"{name} {difference:+.2f}" + (" (console decides)" if unsettled else ""))

    line("First token", new[1]["wall"] - old[1]["wall"])
    means = [later_measure(tokens, "wall") for tokens in (new, old)]
    if means[0][1] and means[0][1] == means[1][1]:
        line("Later tokens, sum", means[0][0] - means[1][0])
    steps = [tokens[1].get("operators", {}) for tokens in (new, old)]
    parts = [f"{op} {steps[0][op]-steps[1][op]:+.2f}" for op in sorted(steps[0].keys() & steps[1].keys())]
    if parts:
        lines.append("First token by operator, for finding causes: " + ", ".join(parts))
    return lines


def handover_lines(new, old, version, mhz):
    lines = [f"Handover check, emulator {version}, {mhz} MHz card, new minus old, in ms. Not a forecast"]
    later = sorted(new.keys() & old.keys() - {1})
    for name, tokens in (("First token", [1]), ("Later tokens, sum", later)):
        rows = defaultdict(float)
        for i in tokens:
            rows["total"] += new[i]["wall"] - old[i]["wall"]
            steps = [run[i].get("operators", {}) for run in (new, old)]
            for op in steps[0].keys() | steps[1].keys():
                rows[op] += steps[0].get(op, 0) - steps[1].get(op, 0)
        if not tokens:
            continue
        lines.append(f"{name} {rows.pop('total'):+.2f}")
        for op, difference in sorted(rows.items()):
            slower = "  SLOWER, explain before the console run" if difference > SLOWER_MS else ""
            lines.append(f"  operator {op} {difference:+.2f}{slower}")
    return lines


def read_json(path):
    return json.loads(path.read_text())


def clock(text):
    stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("capture and forecast timestamps need a timezone")
    return stamp.astimezone(timezone.utc)


def ms(value):
    return int(value) / COUNT_PER_MS


def receipt(text):
    tokens = defaultdict(dict)
    phases = defaultdict(dict)
    queue = {}
    ops = defaultdict(dict)
    fans = {}
    end, ids, long_reply = {}, {}, {}
    for _, kind, fields in SUMMARY.findall(text):
        row = dict(re.findall(r"(\w+)=([^,]+)", fields))
        if kind == "END":
            end = row
        elif kind == "IDS":
            ids = row
        elif kind == "REPLY":
            long_reply = row
        elif "i" in row:
            i = int(row["i"])
            if kind == "WAVE":
                if i == 1 and "fan" in row:
                    fans[int(row["l"])] = row["fan"]
            elif kind == "OP" and "wall" in row:
                ops[i][int(row["op"])] = ms(row["wall"])
            elif kind == "PHASE" and "ticks" in row:
                phases[i]["wall"] = ms(row["ticks"])
                if "cpu_ticks" in row:
                    phases[i]["cpu"] = ms(row["cpu_ticks"])
            elif kind == "WAVEQ":
                queue[i] = {key: ms(row[key]) for key in COUNTERS if key in row}
                queue[i]["counts"] = {key: int(row[key]) for key in QUEUE_COUNTS if key in row}
            elif kind == "CPU" and "op" not in row:
                # A token CPU total is distinct from the per-operator
                # controller clocks and from the queue step counter.
                if "cpu_ms" in row:
                    phases[i]["cpu"] = float(row["cpu_ms"])
                elif "cpu_ticks" in row or "ticks" in row:
                    phases[i]["cpu"] = ms(row.get("cpu_ticks", row.get("ticks")))
    steps = end.get("steps", ids.get("steps", long_reply.get("steps")))
    steps = int(steps) if steps is not None else None
    tail = None
    last_phase = max((i for i, row in phases.items() if "wall" in row), default=0)
    if long_reply and steps is not None and last_phase >= 3 and steps >= last_phase:
        # long_reply.py overwrites the last reusable boundary before each
        # continuing step. PHASE measures between boundaries. OP and WAVEQ
        # accumulate in the fixed runtime slot selected by rh.phase.
        count = steps - last_phase + 2
        tail = dict(count=count, phase_first=last_phase-1, queue_first=last_phase)
        tail.update(phases.pop(last_phase-1, {}))
        phases[steps+1] = phases.pop(last_phase)
        tail.update(queue.pop(last_phase, {}))
        if last_phase in ops:
            add_stages(tail, ops.pop(last_phase))

    for source in (phases, queue):
        for i, row in source.items():
            tokens[i].update(row)
    for i, stage in ops.items():
        add_stages(tokens[i], stage)

    if not tokens:
        # Decoder summaries have per-position milliseconds and no WAVEQ.
        for i, (_, duration) in enumerate(DECODE.findall(text), 1):
            tokens[i]["wall"] = float(duration)
    for token in tokens.values():
        if "wall" in token and "wait" in token and token["wall"] >= token["wait"]:
            token["cpu_upper"] = token["wall"] - token["wait"]
    if tail is not None:
        tokens["tail"] = tail

    complete = (end.get("bad") == "0" and end.get("drain") != "0" and end.get("release") != "0"
                if end else bool(re.search(r"^S,err=none\b", text, re.M)))
    route = tuple(fans[i] for i in sorted(fans)) if fans and sorted(fans) == list(range(len(fans))) else ()
    prompt = (int(end["prompt"]), route) if route and "prompt" in end else None
    reply = ms(ids["total"]) if "total" in ids else None
    version = timing_version(text)
    if version == "words-only":
        raise ValueError("words-only build: no PHASE timing, do not score times")
    return dict(tokens=dict(tokens), prompt=prompt, complete=complete, reply=reply, steps=steps,
                timing_version=version)


def add_stages(row, operators):
    row["operators"] = operators
    for name, numbers in PHASES.items():
        if all(op in operators for op in numbers):
            row[name] = sum(operators[op] for op in numbers)


def load_run(directory):
    config = read_json(directory / "ground.json") if (directory / "ground.json").is_file() else {}
    capture = read_json(directory / "capture.json") if (directory / "capture.json").is_file() else {}
    log = directory / "usb.log"
    run = receipt(log.read_text(errors="replace"))
    start = capture.get("started_utc")
    if start:
        run["started"] = clock(start)
    else:
        # Useful for ordering old measurements. A log time alone cannot
        # establish that a prediction was published before capture started.
        stat = log.stat()
        run["started"] = datetime.fromtimestamp(getattr(stat, "st_birthtime", stat.st_mtime), timezone.utc)
    run.update(id=config.get("run", directory.name),
               build=config.get("build", capture.get("target", directory.name)),
               prompt_id=config.get("prompt_id"), known_start=bool(start), config=config)
    if "status" in capture:
        # Older probe receipts can be complete without a token summary.
        run["complete"] = capture["status"] == "complete" and (
            run["complete"] or not run["tokens"])
    return run


def prompt_key(run):
    if run["prompt_id"]:
        return json.dumps(["id", run["prompt_id"]], separators=(",", ":"))
    if run["prompt"]:
        return json.dumps(["route", *run["prompt"]], separators=(",", ":"))
    return ""


def forecast_identity(doc, run):
    if "build" in doc and doc["build"] != run["build"]:
        return False
    if "prompt_id" in doc and doc["prompt_id"] != run["prompt_id"]:
        return False
    if "prompt" in doc:
        expected = doc["prompt"]
        if run["prompt"] != (expected["tokens"], tuple(expected["fans"])):
            return False
    if doc.get("run") == run["id"]:
        return True
    return doc.get("build") == run["build"] and ("prompt" in doc or bool(doc.get("prompt_id")))


def span_metric(span, mapping):
    if span["resource"] == "wall" and span["cause"] == "elapsed":
        phase = span["phase"]
        if phase == "all":
            return "wall"
        if mapping:
            return "phase:" + phase
        return {"dense": "dense", "expert": "experts", "experts": "experts",
                "output": "output", "head": "op:9"}.get(phase)
    if span["phase"] == "all":
        return CAUSES.get((span["resource"], span["kind"], span["cause"]))


def legacy_phases(doc):
    """Only forecasts marked as read with V6's old operator numbers may omit phase_by_op."""
    if isinstance(doc, dict):
        return doc.get("legacy_phase_reader") is True or any(map(legacy_phases, doc.values()))
    return isinstance(doc, list) and any(map(legacy_phases, doc))


def stage_mapping(doc):
    if "phase_by_op" in doc:
        return doc["phase_by_op"]
    phases = {span["phase"] for span in doc["prediction"]["spans"]
              if span["resource"] == "wall" and span["cause"] == "elapsed"}
    if "head" in phases:
        if not legacy_phases(doc):
            raise ValueError("forecast scores 'head' but has no phase_by_op: "
                             "operators cannot be assigned to phases")
        # Legacy ledger/corpus.json assigns operator 10 and the small
        # operator 0 to dense, and scores head as operator 9 alone.
        return {str(op): phase for phase, ops in
                (("dense", (0,1,2,3,4,10)), ("expert", (5,6,7,8)), ("head", (9,)))
                for op in ops}
    return {}


def forecast_metrics(doc):
    """Sum only like-for-like spans in each token window."""
    result = {}
    mapping = stage_mapping(doc)
    for span in doc["prediction"]["spans"]:
        window = span["window"]
        if window == "first":
            i = 1
        elif window.startswith("token:") and window[6:].isdigit():
            i = int(window[6:])
        else:
            continue
        name = span_metric(span, mapping)
        if name is None:
            continue
        value = span.get("duration_ns")
        if value is None:
            value = span["end_ns"] - span["start_ns"]
        bounds = span.get("range_ns") or dict(low=value, high=value)
        if not all(isfinite(v) and v >= 0 for v in (value, bounds["low"], bounds["high"])) or not (
            bounds["low"] <= value <= bounds["high"]
        ):
            raise ValueError("invalid forecast duration")
        previous_low, previous_high = result.get((i, name), (0., 0.))
        result[i, name] = (previous_low + bounds["low"]/1e6, previous_high + bounds["high"]/1e6)
    return result


def find_forecast(directory, grounding, run):
    if not run["known_start"] or not run["complete"]:
        return None
    paths = [directory / "forecast.json"]
    if run["config"].get("forecast"):
        paths.append(directory / run["config"]["forecast"])
    for key in (run["id"], run["build"]):
        if Path(key).name == key:
            paths.extend((grounding / "forecasts" / (key + ".json"),
                          grounding / "events" / (key + "-forecast.json")))
    eligible = []
    for path in dict.fromkeys(paths):
        if not path.is_file() or path.stat().st_mtime >= run["started"].timestamp():
            continue
        try:
            doc = read_json(path)
            if doc.get("schema") != "ground.forecast.v1" or doc.get("mode") != "prospective":
                continue
            made = clock(doc["made_at"])
            if made < run["started"] and forecast_identity(doc, run):
                forecast_metrics(doc)
                eligible.append((made, str(path), doc))
        except (AttributeError, KeyError, TypeError, ValueError):
            # A malformed forecast cannot suppress the console measurement.
            continue
    if eligible:
        _, path, doc = max(eligible, key=lambda row: row[:2])
        return path, doc
    return None


def errors(run, doc):
    result = {}
    mapping = stage_mapping(doc)
    for (i, metric), (lo, hi) in forecast_metrics(doc).items():
        token = run["tokens"].get(i, {})
        if metric.startswith("op:"):
            actual = token.get("operators", {}).get(int(metric[3:]))
        elif metric.startswith("phase:"):
            operators = token.get("operators", {})
            expected = [int(op) for op, name in mapping.items() if name == metric[6:]]
            actual = sum(operators[op] for op in expected) if expected and all(op in operators for op in expected) else None
        else:
            actual = token.get(metric)
        if actual is not None:
            result[i, metric] = (lo-actual, hi-actual)
    return result


def later_measure(tokens, metric, *, steady=False):
    samples = [row[metric] for i, row in tokens.items() if i != "tail"
               and (3 <= int(i) <= 10 if steady else int(i) > 1) and metric in row]
    tail = {} if steady else tokens.get("tail", {})
    # Tail values are totals, each covering count tokens in its own clock.
    extra_count = tail["count"] if metric in tail else 0
    return sum(samples) + tail.get(metric, 0), len(samples) + extra_count


def later_mean(tokens, metric, *, steady=False):
    amount, count = later_measure(tokens, metric, steady=steady)
    return amount / count if count else None


def table_row(run, forecast, delta):
    tokens = run["tokens"]
    amount, observed = later_measure(tokens, "wall")
    count = observed if run["steps"] is None else run["steps"]
    first = tokens.get(1, {}).get("wall")
    reply = run["reply"]
    if reply is None and first is not None and observed == count:
        reply = first + amount
    return dict(run=run["id"], build=run["build"], started_utc=run["started"].isoformat(),
                prompt=prompt_key(run), status="complete" if run["complete"] else "incomplete",
                first_ms=first, later_mean_ms=amount/count if count and observed == count else None,
                later_count=count,
                steady_ms=later_mean(tokens, "wall", steady=True), reply_ms=reply,
                cpu_ms=tokens.get(1, {}).get("cpu"), timing_version=run.get("timing_version"),
                tokens_json=json.dumps(tokens, separators=(",", ":")), forecast=forecast,
                errors_ms_json=json.dumps({f"{i}:{metric}": value for (i, metric), value in delta.items()}))


def register(path, current):
    """Serialize concurrent writers and publish a complete TSV or leave the old one."""
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        if path.exists():
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                if tuple(reader.fieldnames or ()) not in (OLD_COLUMNS, COLUMNS):
                    raise ValueError("unexpected score table columns")
                rows = list(reader)
        if not any(row["run"] == current["run"] for row in rows):
            pending = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent,
                                                 prefix="score-write-", delete=False) as stream:
                    pending = Path(stream.name)
                    writer = csv.DictWriter(stream, COLUMNS, delimiter="\t")
                    writer.writeheader()
                    writer.writerows((*rows, current))
                    stream.flush()
                    os.fsync(stream.fileno())
                pending.replace(path)
            finally:
                if pending is not None:
                    pending.unlink(missing_ok=True)
    return rows


def prior_row(rows, current, directory, queue_results):
    if not current["prompt"]:
        return None
    started = clock(current["started_utc"])
    matching = (row for row in rows if row["prompt"] == current["prompt"]
                and row["status"] == "complete" and row["run"] != current["run"]
                and not (row.get("timing_version") and current.get("timing_version")
                         and row["timing_version"] != current["timing_version"])
                and clock(row["started_utc"]) < started)
    best = max(matching, key=lambda row: clock(row["started_utc"]), default=None)
    if queue_results is None or not queue_results.is_file():
        return best

    # The runner already indexes archived captures. Read candidate receipts
    # between the nearest stored match and this capture without backfilling them.
    with queue_results.open(newline="") as stream:
        candidates = [
            (clock(row["time"]), row["run"]) for row in csv.DictReader(stream, delimiter="\t")
            if row["status"] == "complete" and row["run"] != current["run"]
        ]
    seen = {row["run"] for row in rows}
    for finished, name in sorted(candidates, reverse=True):
        if best and finished <= clock(best["started_utc"]):
            break
        if finished >= started or name in seen or Path(name).name != name:
            continue
        seen.add(name)
        try:
            run = load_run(directory.parent / name)
        except (FileNotFoundError, ValueError):
            continue
        if not (run["complete"] and run["known_start"] and run["started"] < started
                and prompt_key(run) == current["prompt"]):
            continue
        if best is None or run["started"] > clock(best["started_utc"]):
            best = table_row(run, "", {})
    return best


def label(metric):
    if metric.startswith("phase:"):
        return metric[6:]
    if metric.startswith("op:"):
        return "operator " + metric[3:]
    return LABELS.get(metric, metric)


def format_ms(value):
    return f"{value:,.2f} ms" if value is not None else "unavailable"


def report(run, row, prior, delta):
    if prior:
        check_timing_versions(row.get("timing_version"), prior.get("timing_version"))
    status = "" if run["complete"] else " (incomplete)"
    lines = [f"{row['run']}{status} — total {format_ms(row['reply_ms'])}, "
             f"first {format_ms(row['first_ms'])}, later mean {format_ms(row['later_mean_ms'])} "
             f"over {row['later_count']} tokens"]
    first = run["tokens"].get(1, {})
    measured = []
    if row["steady_ms"] is not None:
        measured.append(f"tokens 3–10 mean {format_ms(row['steady_ms'])}")
    if row["cpu_ms"] is not None:
        measured.append(f"first CPU work {format_ms(row['cpu_ms'])}")
    elif "cpu_upper" in first:
        measured.append(f"first CPU at most {format_ms(first['cpu_upper'])}")
    later_cpu = later_mean(run["tokens"], "cpu")
    if later_cpu is not None:
        measured.append(f"later CPU work mean {format_ms(later_cpu)}")
    else:
        later_cap = later_mean(run["tokens"], "cpu_upper", steady=True)
        if later_cap is not None:
            measured.append(f"tokens 3–10 CPU at most {format_ms(later_cap)} on average")
    if measured:
        lines.append(", ".join(measured))
    for title, fields in (("First-token stages", tuple(PHASES)), ("First-token queue", COUNTERS)):
        values = [f"{label(metric)} {first[metric]:,.2f}" for metric in fields if metric in first]
        if values:
            lines.append(title + " in ms — " + ", ".join(values))
    if tail := run["tokens"].get("tail"):
        n = tail["count"]
        values = [f"{label(key)} {tail[key]/n:,.2f} ms" for key in COUNTERS if key in tail]
        if "irqs" in tail.get("counts", {}):
            values.append(f"IRQs {tail['counts']['irqs']/n:,.2f}")
        if values:
            lines.append(f"Tail queue mean over {n} tokens — " + ", ".join(values))
    if row["forecast"]:
        lines.append("Forecast error in ms, prediction minus console")
        grouped = defaultdict(list)
        for (i, metric), bounds in delta.items():
            grouped["First" if i == 1 else "Later mean", metric].append(bounds)
        ranked = []
        for (window, metric), values in grouped.items():
            lo, hi = map(mean, zip(*values))
            difference = f"{lo:+.2f}" if lo == hi else f"{lo:+.2f} to {hi:+.2f}"
            ranked.append((max(abs(lo), abs(hi)), f"{window} {label(metric)} {difference}"))
        ranked.sort(reverse=True)
        if ranked:
            # Keep all metrics while bounding the number of output lines.
            available = 12 - len(lines) - 2
            width = (len(ranked)+available-1)//available
            for i in range(0, len(ranked), width):
                lines.append(", ".join(cell for _, cell in ranked[i:i+width]))
        else:
            lines.append("No comparable forecast fields")
    else:
        lines.append("No forecast")
    if prior:
        old = json.loads(prior["tokens_json"])
        new = run["tokens"]
        changes = []
        prior_mean = prior["later_mean_ms"]
        for i, name in ((1, "First"), (2, "Later mean")):
            values = []
            for metric in ("wall", *COUNTERS, "cpu"):
                if i == 1:
                    a, b = new.get(1, {}).get(metric), old.get("1", {}).get(metric)
                elif metric == "wall":
                    a, b = row["later_mean_ms"], float(prior_mean) if prior_mean not in ("", None) else None
                else:
                    a, b = later_mean(new, metric), later_mean(old, metric)
                if a is not None and b is not None:
                    values.append(f"{label(metric)} {a-b:+.2f}")
            if i == 1 and row["reply_ms"] is not None and prior["reply_ms"] not in ("", None):
                values.insert(0, f"reply {row['reply_ms']-float(prior['reply_ms']):+.2f}")
            if values:
                changes.append(f"{name} vs {prior['run']} in ms — " + ", ".join(values))
        lines.extend(changes)
    else:
        lines.append("No earlier matching run in the score table or queue archive")
    return lines


def score(directory, grounding=GROUNDING, table=None, queue_results=None):
    run = load_run(directory)
    match = find_forecast(directory, grounding, run)
    forecast, doc = match if match else ("", None)
    delta = errors(run, doc) if doc else {}
    row = table_row(run, forecast, delta)
    rows = register(grounding / "run-scores.tsv" if table is None else table, row)
    if queue_results is None and directory.parent.resolve() == QUEUE_RUNS:
        queue_results = QUEUE_RESULTS
    return report(run, row, prior_row(rows, row, directory, queue_results), delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--table", type=Path, help="write to a separate TSV for checking")
    parser.add_argument("--against", type=Path, metavar="LOG",
                        help="compare two emulator logs, run_dir being the new build's log")
    parser.add_argument("--card-mhz", type=int, nargs=2, metavar=("NEW", "OLD"), default=(None, None))
    parser.add_argument("--handover", action="store_true",
                        help="with --against: list steps that got slower, before a console run; no ranking")
    args = parser.parse_args()
    if args.handover and not args.against:
        parser.error("--handover needs --against")
    if not args.against and args.card_mhz != (None, None):
        parser.error("--card-mhz needs --against")
    try:
        if args.against:
            lines = compare_emulated(args.run_dir.read_text(errors="replace"),
                                     args.against.read_text(errors="replace"),
                                     clocks=args.card_mhz, handover=args.handover)
        else:
            lines = score(args.run_dir, table=args.table)
        for line in lines:
            print(line)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
