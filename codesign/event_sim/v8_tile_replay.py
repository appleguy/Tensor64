"""Price the two observed active-reader prefill tile orders as a sensitivity."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from codesign.tick_e2e.issue_choice import choose_kernel_schedule


def rows(log, tag):
    for line in log.splitlines():
        if not line.startswith(tag + ","):
            continue
        fields = line.split(",")
        i = next(i for i, field in enumerate(fields) if "=" in field)
        yield tuple(fields[1:i]), {k: int(v) for k, v in (x.split("=") for x in fields[i:])}


def read_demands(log_path, requests_path):
    log = log_path.read_text()
    tiles, traffic = {}, {}
    for (arm, _), row in rows(log, "TILE"):
        tiles.setdefault(arm, []).append(row)
    for key, row in rows(log, "TRAFFIC"):
        traffic[key] = row
    bindings = {arm: row for (arm,), row in rows(log, "BIND")}
    kv = {arm: row for (arm,), row in rows(log, "KV")}
    route = {arm: row for (arm,), row in rows(log, "ROUTE")}
    if any(row["rank_diffs"] for row in route.values()) or any(
            row["key_diff"] or row["value_diff"] for row in kv.values()):
        raise ValueError("tile cases do not preserve ranked choices and KV")
    packets = {arm: Counter() for arm in tiles}
    tile_packets = defaultdict(Counter)
    with gzip.open(requests_path, "rt", newline="") as stream:
        for line in csv.DictReader(stream):
            arm, tile = line["arm"], int(line["tile"])
            packet = line["role"], int(line["lba"]), int(line["sectors"])
            packets[arm][packet] += 1
            tile_packets[arm, tile][packet] += 1
    demands = {}
    for arm, tile in tiles.items():
        cursor = 0
        for i, spec in enumerate(tile):
            if spec["pos"] != cursor or spec["predict_last"] != int(i == len(tile) - 1):
                raise ValueError("tile positions or predictor fence changed")
            cursor += spec["n"]
        if cursor != kv[arm]["pos"]:
            raise ValueError("tile coverage does not match KV")
        pi_calls = sum(packets[arm].values())
        pi_bytes = sum(sectors * 512 * n for (_, _, sectors), n in packets[arm].items())
        attention_hits = [(sectors, n - 1) for (role, _, sectors), n in packets[arm].items()
                          if role == "attn" and n > 1]
        attn_hits = sum(n for _, n in attention_hits)
        attn_hit_bytes = sum(sectors * 512 * n for sectors, n in attention_hits)
        expert = {kind: traffic[arm, kind] for kind in ("hit", "fill", "bypass")}
        if (attn_hits != bindings[arm]["hits"]
                or sum(v["calls"] for v in expert.values()) != sum(
                    n for (role, _, _), n in packets[arm].items() if role in ("gate", "down"))
                or sum(v["padded"] for v in expert.values()) != sum(
                    sectors * 512 * n for (role, _, sectors), n in packets[arm].items()
                    if role in ("gate", "down"))):
            raise ValueError("expert or attention demand differs from callbacks")
        per_tile = []
        seen = set()
        for i, spec in enumerate(tile, 1):
            calls = tile_packets[arm, i]
            if not calls:
                raise ValueError("missing callback demand for prefill tile")
            hits = [(sectors, n) for (role, lba, sectors), n in calls.items()
                    if role == "attn" and (role, lba, sectors) in seen]
            per_tile.append(dict(**spec, pi_calls=sum(calls.values()),
                                 pi_bytes=sum(sectors * 512 * n for (_, _, sectors), n in calls.items()),
                                 attention_repeats=sum(n for _, n in hits),
                                 attention_repeat_bytes=sum(sectors * 512 * n for sectors, n in hits)))
            seen.update(calls)
        if (sum(r["attention_repeats"] for r in per_tile) != attn_hits
                or sum(r["pi_calls"] for r in per_tile) != pi_calls):
            raise ValueError("callback demand outside declared tiles or repeated within one tile")
        name = "+".join(str(t["n"]) for t in tile)
        demands[name] = dict(pi_calls=pi_calls, pi_bytes=pi_bytes, expert=expert,
                             attn_hits=attn_hits, attn_hit_bytes=attn_hit_bytes,
                             sd_calls_if_other_cold=pi_calls - attn_hits - expert["hit"]["calls"],
                             sd_bytes_if_other_cold=pi_bytes - attn_hit_bytes - expert["hit"]["padded"],
                             attention_jobs=kv[arm]["jobs"], query_rows=route[arm]["logical_rows"],
                             positions=kv[arm]["pos"], active_waves=bindings[arm]["waves"], tiles=per_tile)
    return demands


def price(demands, capture):
    phase = capture["phases"][1]
    hz = capture["hz"]
    singleton = phase["singleton"]
    rail = phase["rail"]
    operators = phase["operators"]
    ms = lambda ticks: ticks * 1000 / hz
    sd_per_byte = singleton["wait"] / singleton["bytes"]
    sd_submit = singleton["select"] / singleton["calls"]
    pi_per_byte = rail["pi"] / phase["pi_bytes"]
    pi_control = sum(rail[k] for k in ("cache", "arm", "join", "restore")) / phase["calls"]
    v_cold = capture["value"][0]
    # Same four ranks across the two tapes. Each expert evaluates 16 gate/up
    # and 12 down projections per position. Other compute is left unpriced.
    def use_per_job(role, jobs):
        return (operators[role]["wall"] - operators[role]["reader"]) / jobs

    ranking = {}
    for name, demand in demands.items():
        expert = demand["expert"]
        post = demand["sd_calls_if_other_cold"]
        sd_bytes = demand["sd_bytes_if_other_cold"]
        gate_jobs = demand["query_rows"] * 4 * 16
        down_jobs = demand["query_rows"] * 4 * 12
        v_jobs = demand["positions"] * v_cold["bands"]
        demand["priced_jobs"] = dict(gate=gate_jobs, down=down_jobs, value=v_jobs)
        compute = round(gate_jobs * use_per_job("gate", phase["mix"]["projects"])
                        + down_jobs * use_per_job("down", phase["projection"]["djobs"])
                        + v_jobs * v_cold["body"] / v_cold["jobs"])
        sd = round(sd_bytes * sd_per_byte + post * sd_submit)
        pi = round(demand["pi_bytes"] * pi_per_byte + demand["pi_calls"] * pi_control)
        demand["serial_sensitivity_ms"] = dict(
            sd=ms(sd), pi=ms(pi), projection_proxy=ms(compute),
            fills_sd=ms(expert["fill"]["padded"] * sd_per_byte
                        + expert["fill"]["calls"] * sd_submit))
        ranking[("observed-common-kernel", name)] = dict(kernel_ticks=compute, sd_ticks=sd,
                                                         pi_ticks=pi, other_ticks=0)
    incumbent = ("observed-common-kernel", "32+1")
    offline, estimates = choose_kernel_schedule(ranking, incumbent)
    # Routes and tile-specific setup costs are unavailable at this choice
    # boundary, including which retained experts later decisions will use.
    causal, _ = choose_kernel_schedule({k: dict(v, other_ticks=None) for k, v in ranking.items()},
                                       incumbent)
    return dict(offline=offline[1], causal_incumbent=causal[1], demands=demands,
                serial_delta_ms=ms(estimates[incumbent]["total_ticks"] - estimates[offline]["total_ticks"]),
                sd_ticks_per_byte=sd_per_byte, sd_submit_ticks=sd_submit,
                pi_ticks_per_byte=pi_per_byte, pi_control_ticks=pi_control)


def reconcile_observed(first_one, first_thirty_two, forecast):
    """Replay measured post-prefill decisions without changing the causal choice."""
    def arm(result):
        hz = result["hz"]
        phases = []
        for phase in result["phases"]:
            observed = dict(i=phase["i"], wall_ms=phase["ticks"] * 1000 / hz)
            for field in ("input", "output", "sd_calls", "sd_bytes", "calls", "pi_bytes"):
                if field in phase:
                    observed[field] = phase[field]
            if "sd_bytes" in observed:
                service = (observed["sd_bytes"] * forecast["sd_ticks_per_byte"]
                           + observed["sd_calls"] * forecast["sd_submit_ticks"]
                           + observed["pi_bytes"] * forecast["pi_ticks_per_byte"]
                           + observed["calls"] * forecast["pi_control_ticks"])
                observed["serial_rail_ms"] = service * 1000 / hz
            phases.append(observed)
        ids = result["ids"]
        return dict(prefill=phases[1], decode=phases[2:], prefill_output=ids["prefill"],
                    stop=bool(ids["stop"]), whole_ms=ids["total"] * 1000 / hz)

    if first_one["hz"] != first_thirty_two["hz"]:
        raise ValueError("tile captures use different clocks")
    one, thirty_two = arm(first_one), arm(first_thirty_two)
    def trajectory(row):
        decisions = [(step["input"], step["output"]) for step in row["decode"]]
        return row["prefill_output"], row["stop"], decisions

    same_decisions = trajectory(one) == trajectory(thirty_two)
    prefill_saved = thirty_two["prefill"]["wall_ms"] - one["prefill"]["wall_ms"]
    return dict(first_one=one, first_thirty_two=thirty_two, same_decisions=same_decisions,
                prefill_saved_ms=prefill_saved,
                prefill_residual_ms=prefill_saved - forecast["serial_delta_ms"],
                whole_saved_ms=thirty_two["whole_ms"] - one["whole_ms"] if same_decisions else None,
                causal_incumbent=forecast["causal_incumbent"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("price_capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    demands = read_demands(args.log, args.requests)
    sample = json.loads(args.price_capture.read_text())["result"]
    result = price(demands, sample)
    result.update(source=[str(args.log), str(args.requests), str(args.price_capture)],
                  author="tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d")
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
