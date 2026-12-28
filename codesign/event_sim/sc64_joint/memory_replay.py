"""Run a local-memory profile with the original signed readout and first step."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .ledger import check
from .pack_trace import execute
from .pack_trace_score import marker_cost, reduce
from .run import read_log
from .signed_handoff import DONORS, MODES, bind, files, program, schedules
from .signed_handoff_score import check_case


def compare(reference, candidate, pair=False):
    """Compare every model record up to the simulator's source-dependent footer."""
    def body(log):
        text, delimiter, tail = log.partition("\n- /")
        check(delimiter and "Verilog $finish" in tail and text.endswith("\nHANDOFF_OK"),
              "incomplete handoff")
        return text.splitlines()

    a, b = body(reference), body(candidate)
    if pair:
        from .word_pair import reference_lines
        a = reference_lines(a)
    for index, (old, new) in enumerate(zip(a, b), 1):
        check(old == new, f"changed signed record {index}")
    check(len(a) == len(b), "record count changed")
    return len(a)


def cases(root, build, prior, marked=False):
    check(build != prior, "use an independent build")
    for d, m, series, tr, layers in schedules(root):
        windows = bind(series, tr, layers, d)
        head, frame, original = files(prior, d, m)
        check(head.read_text() == series.render() and frame.read_text() == program(series, windows),
              "different signed input")
        log = files(build, d, m)[2] if marked else build / f"unmarked_{d}_{m}.log"
        yield (d, 0 if marked else None, series, tr, windows, head, frame, log), m, original


def score(items, pair=False):
    result = {}
    for (d, _, series, tr, windows, _, _, log), mode, original in items:
        text = read_log(log, "HANDOFF_OK")
        count = compare(read_log(original, "HANDOFF_OK"), text, pair)
        row, _ = check_case(text, series, tr, windows)
        result[d + "_" + mode] = dict(row["metrics"], equal_lines=count, layers=len(row["layers"]))
    check(set(result) == {d + "_" + m for d in DONORS for m in MODES}, "missing signed schedule")
    names = ("equal_lines", "layers", "sd_total", "sd_sectors", "commits_after_idle",
             "requests", "filled", "seams", "separate_25", "row_checks", "miss_reserved")
    metrics = {key: sum(r[key] for r in result.values()) for key in names}
    metrics.update({k + "_elapsed": v["elapsed"] for k, v in result.items()})
    if pair:
        metrics["handoff_control_init_warnings"] = len(result)
    return dict(metrics=dict(metrics, cases=len(result)), cases=result)


def score_markers(items, matched):
    """Separate guest marker transactions from the RAM change."""
    metrics, runs = {}, {}
    for (d, capture, series, tr, windows, _, _, log), mode, original in items:
        check(capture == 0, "expected frame markers with recording off")
        text = read_log(log, "HANDOFF_OK")
        _, reference = check_case(read_log(original, "HANDOFF_OK"), series, tr, windows)
        bus, _, data = reduce(text, 0, series, tr, windows)
        data.update(marker_cost(reference, bus, data))
        if mode == "all":
            previous = read_log(matched / f"pack_{d}_0.log", "HANDOFF_OK")
            data["equal_lines"] = compare(previous, text)
        key = d + "_" + mode
        runs[key] = data
        for field in ("elapsed", "unmarked", "marked", "marker_delta", "beyond_marker",
                      "first_shift", "jobs", "sectors", "equal_lines"):
            if field in data:
                metrics[key + "_" + field] = data[field]
    check(set(runs) == {d + "_" + m for d in DONORS for m in MODES}, "missing marked schedule")
    return dict(metrics=dict(metrics, cases=len(runs)), cases=runs)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "build", "prior", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--marked", type=Path, metavar="PACKED_BUILD",
                        help="Run the marked recorder-off control and compare the two filled schedules")
    parser.add_argument("--pair", action="store_true", help="Check reference-only memory-file warning")
    args = parser.parse_args()
    if args.marked and args.pair:
        parser.error("direct memory comparison is unmarked")
    items = list(cases(args.root.resolve(), args.build.resolve(), args.prior.resolve(),
                       marked=args.marked is not None))
    with ThreadPoolExecutor(max_workers=4) as pool:
        success = list(pool.map(execute, [case for case, _, _ in items]))
    check(all(success), "local memory replay failed")
    data = score_markers(items, args.marked) if args.marked else score(items, args.pair)
    with args.out.open("x") as dest:
        json.dump(data, dest, indent=2)
        dest.write("\n")
    print(json.dumps(data["metrics"]))


if __name__ == "__main__":
    cli()
