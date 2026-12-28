"""Run a local-memory profile with the original signed readout and first step."""
from concurrent.futures import ThreadPoolExecutor
import json

from .ledger import check
from .pack_trace import execute, parse
from .run import read_log
from .signed_handoff import DONORS, MODES, bind, files, program, schedules
from .signed_handoff_score import check_case


def compare(reference, candidate):
    """Compare every model record up to the simulator's source-dependent footer."""
    def body(log):
        text, delimiter, tail = log.partition("\n- /")
        check(delimiter and "Verilog $finish" in tail and text.endswith("\nHANDOFF_OK"),
              "incomplete handoff")
        return text.splitlines()

    a, b = body(reference), body(candidate)
    for index, (old, new) in enumerate(zip(a, b), 1):
        check(old == new, f"changed signed record {index}")
    check(len(a) == len(b), "record count changed")
    return len(a)


def cases(root, build, prior):
    check(build != prior, "use an independent build")
    for d, m, series, tr, layers in schedules(root):
        windows = bind(series, tr, layers, d)
        head, frame, original = files(prior, d, m)
        check(head.read_text() == series.render() and frame.read_text() == program(series, windows),
              "different signed input")
        yield (d, None, series, tr, windows, head, frame, build / f"unmarked_{d}_{m}.log"), m, original


def score(items):
    result = {}
    for (d, _, series, tr, windows, _, _, log), mode, original in items:
        text = read_log(log, "HANDOFF_OK")
        count = compare(read_log(original, "HANDOFF_OK"), text)
        row, _ = check_case(text, series, tr, windows)
        result[d + "_" + mode] = dict(row["metrics"], equal_lines=count, layers=len(row["layers"]))
    check(set(result) == {d + "_" + m for d in DONORS for m in MODES}, "missing signed schedule")
    names = ("equal_lines", "layers", "sd_total", "sd_sectors", "commits_after_idle",
             "requests", "filled", "seams", "separate_25", "row_checks", "miss_reserved")
    metrics = {key: sum(r[key] for r in result.values()) for key in names}
    metrics.update({k + "_elapsed": v["elapsed"] for k, v in result.items()})
    return dict(metrics=dict(metrics, cases=len(result)), cases=result)


def cli():
    paths, out = parse(__doc__, score=True)
    items = list(cases(*paths))
    with ThreadPoolExecutor(max_workers=4) as pool:
        success = list(pool.map(execute, [case for case, _, _ in items]))
    check(all(success), "local memory replay failed")
    data = score(items)
    with out.open("x") as dest:
        json.dump(data, dest, indent=2)
        dest.write("\n")
    print(json.dumps(data["metrics"]))


if __name__ == "__main__":
    cli()
