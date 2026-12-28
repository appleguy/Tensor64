"""Measure how a rank permutation changes opportunities to keep CMD18 open.

Use two selected b01 layers from Sim's packed A12 TAPER888 table. Run a
third, otherwise identical arm where one cross-rank continuation hint is
cleared. All service edges are 100 MHz ticks. Selector work is VR4300 Count.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .ledger import bind, check, run_layer, stem
from .ledger_score import ERRORS, load


MODES = ("off", "paid", "half", "free")
LAYERS = (2, 6)


def table_order(entries, depths):
    index = 0
    check(len(depths) == 4 and len(entries) == 625, "incomplete order table")
    for d in depths:
        check(0 <= d < 5, "bad depth")
        index = index*5+d
    packed = entries[index]
    slots = [(packed >> (2*j)) & 3 for j in range(4)]
    check(0 <= packed < 256 and sorted(slots) == list(range(4)), "bad permutation")
    return slots


def boundary(row):
    jobs = row["demand_jobs"]
    return [i for i, (a, b) in enumerate(zip(jobs, jobs[1:]))
            if a["rank"] != b["rank"] and a["file_sector"]+a["sectors"] == b["file_sector"]]


def ranges(layer):
    spans = []
    for cart, length, start, price in sorted(layer.descriptors, key=lambda d: d[2]):
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], start+length)
        else:
            check(not spans or spans[-1][1] < start, "overlapping SD ranges")
            spans.append((start, start+length))
    return spans


def validate(a, b, table, i):
    first, second = [bind(x, i, release_mode="taper888") for x in (a, b)]
    down = {1332: "288", 1518: "420"}[first.bundle//512]
    order = table_order(table["entries"][down], a["depths"])
    check(order == b["service_to_logical"] and
          [order.index(r) for r in range(4)] == b["logical_to_service"] and
          a["keys"] == b["keys"] == b["original_keys"] and
          [a["keys"][r] for r in order] == b["service_keys"] and
          [a["prefix_owners"][r] for r in order] == b["prefix_owners"],
          "permutation changed owner")
    for k in ("layer", "early_jobs", "first_early", "first_demand",
              "terminal_window", "body_wrap_count"):
        check(a[k] == b[k], "different "+k)
    check(a["layer"] == i and first.bundle == second.bundle and
          len(first.descriptors) == len(second.descriptors) and
          ranges(first) == ranges(second), "unmatched rank demand")
    def pieces(x):
        keys = x.get("service_keys", x["keys"])
        check(all(keys[p["rank"]] == p["key"] for p in x["pi"]), "wrong PI expert")
        return sorted((p["key"], p["file_byte_offset"], p["size"]) for p in x["pi"])
    check(pieces(a) == pieces(b), "different file fragments")
    check(b["controller_count"]-a["controller_count"] == b["selector_count"] ==
          table["estimated_fee_count"], "bad selector price")
    check(a["count"]-a["pi"][-1]["joined"] == b["count"]-b["pi"][-1]["joined"],
          "different work after last join")
    return first, second


def select(frozen, order, table):
    check(order["id"] == "b01" and order["step"] == 1 and order["tick"] == "Count" and
          order["release_variant"] == "d-prefix888-taper-v1" and
          order["execution_order"] == "table", "unexpected table trace")
    for donor in (1, 6):
        key = f"retain38/resident{donor}/signed-d/d-complete"
        old = frozen[key]["b01"]
        check(old["id"] == "b01" and old["step"] == 1, "unexpected reference")
        for i, (pair, new) in enumerate(zip(old["layers"], order["results"][key], strict=True)):
            original = pair[0]
            layers = validate(original, new, table, i)
            if i in LAYERS:
                yield f"r{donor}_l{i}", (original, new), layers


def arms(build, tag, source, layers, mode):
    yield "logical", (build, "order_"+tag+"_logical", layers[0], mode, None)
    yield "table", (build, "order_"+tag+"_table", layers[1], mode, None)
    if mode != "off" and boundary(source[0]):
        cut, = boundary(source[0])
        yield "break", (build, "order_"+tag+"_break", layers[0], mode, cut)


def compare(a, b, fee):
    delta = {k: b[k]-a[k] for k in ("joined", "head", "visible", "active_pi", "stops",
                                    "joins", "blocked", "catchup", "polls", "sd_bytes")}
    delta["net_us"] = delta["joined"]/100 + fee/46.875
    return delta


def score(build, pairs, modes):
    raw, reports, metrics = {}, {}, {}
    for tag, source, layers in pairs:
        a, b = source
        fee = b["selector_count"]
        result = dict(order=b["service_to_logical"], logical_keys=a["keys"],
                      service_keys=b["service_keys"], depths=a["depths"], cursor=layers[0].cursor,
                      fee_count=fee, solver_net_count=b["count"]-a["count"]+fee,
                      terminal_tail_count=a["count"]-a["pi"][-1]["joined"],
                      adjacent_ranks=[boundary(a), boundary(b)], modes={})
        reports[tag] = result
        for mode in modes:
            cases = {}
            for arm, args in arms(build, tag, source, layers, mode):
                _, bank, layer, _, cut = args
                name = stem(bank, layer, mode)
                check(name not in raw, "duplicate rank case")
                raw[name] = cases[arm] = load(*args)
            left, right = cases["logical"], cases["table"]
            row = dict(delta=compare(left["end"], right["end"], fee))
            result["modes"][mode] = row
            metrics[f"{tag}_{mode}_net_us"] = row["delta"]["net_us"]
            if "break" in cases:
                cut, = boundary(a)
                control = cases["break"]
                changed = [i for i,(x,y) in enumerate(zip(left["sd"], control["sd"], strict=True))
                           if x["carried"] != y["carried"]]
                check(changed == [cut] and left["sd"][cut]["carried"] and
                      left["sd"][:cut] == control["sd"][:cut] and
                      left["sd"][cut]["rx"] == control["sd"][cut]["rx"],
                      "did not isolate one continuation")
                row["break_minus_logical"] = compare(left["end"], control["end"], 0)
                row["table_minus_break"] = compare(control["end"], right["end"], fee)
                row["next_rx_cost"] = (control["sd"][cut+1]["rx_first"]-
                                       left["sd"][cut+1]["rx_first"])
                metrics[f"{tag}_{mode}_break_ticks"] = row["break_minus_logical"]["joined"]
                metrics[f"{tag}_{mode}_next_rx_cost"] = row["next_rx_cost"]
    metrics.update(cases=len(raw), witnesses=len(pairs))
    for k in ERRORS + ["words", "requests", "jobs", "posts", "joins", "wrap", "visits"]:
        metrics[k] = sum(x["end"][k] for x in raw.values())
    return dict(observed=raw), dict(metrics=metrics, pairs=reports)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("frozen", "order", "table", "build", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    args = parser.parse_args()
    pairs = list(select(*(json.loads(f.read_text()) for f in (args.frozen, args.order, args.table))))
    check(len(pairs) == 4, "missing pair")
    build = args.build.resolve()
    if args.run:
        work = [item for pair in pairs for mode in args.modes
                for arm, item in arms(build, *pair, mode)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            done = list(pool.map(lambda item: run_layer(*item), work))
        check(all(done), "incomplete rank replay")
        return
    raw, summary = score(build, pairs, args.modes)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("events", raw), ("summary", summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value, f, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
