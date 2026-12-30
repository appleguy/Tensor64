"""Price the two observed active-reader prefill tile orders as a sensitivity."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from codesign.event_sim.v8_value_replay import early_ordinals
from codesign.tick_e2e.issue_choice import choose_kernel_schedule
from codesign.tick_e2e.whole_split import exposed_cold_sd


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


def host_batches(fanout_path, rank_path):
    """Treat the oracle as current observed demand for offline replay only."""
    with rank_path.open(newline="") as stream:
        rank_counts = Counter((int(row["tile"]), int(row["layer"]), int(row["expert"]))
                              for row in csv.DictReader(stream))
    batches, seen = [], set()
    with fanout_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[k]) for k in ("tile", "layer", "expert"))
            fanout = int(row["fanout"])
            if key in seen or rank_counts.pop(key, 0) != fanout:
                raise ValueError("expert fanout differs from ranked rows")
            seen.add(key)
            if fanout:
                batches.append((*key, fanout, row["kind"]))
    if rank_counts:
        raise ValueError("ranked expert has no batch")
    return batches


def measured_batches(result):
    """Use only the physical prefill masks and anonymous per-expert fanout."""
    for wave in result["waves"]:
        if wave["phase"] != 1:
            continue
        for expert, fanout in enumerate(wave["fanout"]):
            if not fanout:
                continue
            kinds = [kind for kind in ("hit", "fill", "bypass") if wave[kind] & 1 << expert]
            kind, = kinds
            if kind != "bypass" and wave.get("prefix", 0) & 1 << expert:
                kind = "prefix_" + kind
            yield wave["tile"], wave["layer"], expert, fanout, kind


def rolling_population(batches, model, phase):
    """Check prefill bypass lifetimes against the aggregate queue receipt."""
    layers = {row["layer"]: row for row in model["expert_layers"]}
    counts = Counter(batches=0, packets=0, bytes=0, ahead=0, pi_early=0)
    for _, layer, _, _, kind in batches:
        if kind not in ("bypass", "prefix_hit", "prefix_fill"):
            continue
        geometry = layers[layer]
        roles = [packet["role"] for packet in geometry["packets"]]
        cut = roles.index("down")
        if not cut or any(role not in ("gate", "up") for role in roles[:cut]) or any(
                role != "down" for role in roles[cut:]):
            raise ValueError("invalid rolling activation cut")
        # Full bypass can post across activation and has two cold PIs.
        # A prefix slot rolls only the down suffix, with one cold PI.
        cold_pi = 2
        if kind != "bypass":
            roles = roles[cut:]
            cold_pi = 1
        counts.update(batches=1, packets=len(roles), ahead=len(roles) - 1,
                      pi_early=len(roles) - cold_pi,
                      bytes=sum(geometry["roles"][role]["padded_bytes"] for role in roles))
    queue = phase["ring"]
    if (any(queue[edge] != counts["packets"] for edge in ("posted", "ready", "pi", "use", "release"))
            or queue["bytes"] != counts["bytes"] or queue["ahead"] != counts["ahead"]
            or phase["rpi"]["early"] != counts["pi_early"]):
        raise ValueError("rolling lifetimes disagree with prefill queue receipt")
    return dict(counts)


def expert_exposure(batches, model, schedule, prices, use_ticks):
    """Price SD readiness against the prior packet's complete consumer lifetime.

    Bypass rolling permits a post after each predecessor joins. A retained
    fill follows its checked action table. No SD credit crosses a batch.
    PI service stays serial in this view; rolling PI and retained PI waits
    need separate receipts or an explicitly calibrated overlap model.
    """
    layers = {row["layer"]: row for row in model["expert_layers"]}
    early = {row["layer"]: {chunk["first"] + i
                              for chunk in row["chunks"] if chunk.get("actions")
                              for i in early_ordinals(chunk["actions"], chunk["count"])}
             for row in schedule["experts"]}
    totals = defaultdict(Counter)
    sd_rate = prices["sd_ticks_per_byte"]
    pi_rate = prices["pi_ticks_per_byte"]
    for tile, layer, _, fanout, kind in batches:
        if kind not in ("fill", "bypass", "hit", "prefix_hit", "prefix_fill"):
            raise ValueError("unknown expert residency")
        geometry = layers[layer]
        previous_use = 0
        previous_role = None
        for ordinal, packet in enumerate(geometry["packets"]):
            role = packet["role"]
            prefix = kind.startswith("prefix_")
            residence = ("bypass" if role == "down" else kind.removeprefix("prefix_")) if prefix else kind
            cost = totals[tile, residence]
            size = geometry["roles"][role]["padded_bytes"]
            ticks = use_ticks["down" if role == "down" else "gate"] * fanout
            cost.update(pi_bytes=size, pi_calls=1, use_ticks=ticks,
                        pi_ticks=round(size * pi_rate) + round(prices["pi_control_ticks"]))
            if residence != "hit":
                sd = round(size * sd_rate)
                if residence == "bypass":
                    admitted = previous_role == "down" if prefix else ordinal > 0
                else:
                    admitted = ordinal in early[layer]
                cost.update(sd_calls=1, sd_bytes=size, sd_service_ticks=sd,
                            sd_submit_ticks=round(prices["sd_submit_ticks"]), early=int(admitted),
                            sd_exposed_ticks=exposed_cold_sd(sd, previous_use, early=admitted))
            previous_use = ticks
            previous_role = role
    return [dict(tile=tile, residence=kind, **row) for (tile, kind), row in sorted(totals.items())]


def attention_exposure(tiles, model, schedule, sd_rate, use_ticks):
    """Replay cold attention cuts, preserving the last-layer KV-only fence."""
    if len(tiles) not in (1, 2) or any(n <= 0 for n in tiles):
        raise ValueError("attention exposure supports one whole prompt or one KV/predicting split")
    runs = {row["layer"]: row for row in schedule["attention_runs"]}
    chunks = defaultdict(list)
    for row in schedule["chunks"]:
        _, layer, role = row["id"].split(".")
        if role in ("q", "k", "v", "o"):
            chunks[int(layer), role].append(row)
    last = model["layers"] - 1
    totals = []
    for tile, n in enumerate(tiles):
        cold = Counter()
        for layer, roles in enumerate(model["attention"]):
            if tile and layer != last:
                continue
            wanted = ("q", "k", "v", "o")
            if layer == last and len(tiles) == 2:
                wanted = ("q", "o") if tile else ("k", "v")
            run = runs.get(layer) if not tile else None
            work = [role for role in wanted for _ in range(roles[role]["bands"])]
            if run:
                if (tuple(run.get("roles", ("q", "k", "v", "o"))) != wanted
                        or run["first"] != 0 or run["count"] != len(work)):
                    raise ValueError("attention run crosses the tile fence")
                early = early_ordinals(run["actions"], len(work))
            else:
                early, start = set(), 0
                for role in wanted:
                    for row in chunks[layer, role]:
                        if row.get("actions"):
                            early.update(start + row["first"] + x for x in
                                         early_ordinals(row["actions"], row["count"]))
                    start += roles[role]["bands"]
            previous_use = 0
            for j, role in enumerate(work):
                size = roles[role]["padded_bytes"]
                service = round(size * sd_rate)
                cold.update(calls=1, bytes=size, early=int(j in early), serial=service,
                            exposed=exposed_cold_sd(service, previous_use, early=j in early))
                consumers = 1 if layer == last and role in ("q", "o") else n
                previous_use = use_ticks[role] * consumers
        totals.append(dict(tile=tile, **cold))
    return totals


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
            # Exposed SD is a partition. PI issue-to-idle and RSP use can
            # overlap, so the nested wait samples are reported separately.
            if all(key in phase for key in ("rail", "singleton", "ring")):
                rail = phase["rail"]
                rolling_wait = (phase["ring"] or {}).get("wait", 0)
                total_wait = rail["sd"]
                other_wait = total_wait - phase["singleton"]["wait"] - rolling_wait
                if other_wait < 0:
                    raise ValueError("SD exposure partitions exceed the rail bracket")
                observed["exposure_ms"] = dict(
                    sd=total_wait * 1000 / hz,
                    sd_singleton=phase["singleton"]["wait"] * 1000 / hz,
                    sd_rolling=rolling_wait * 1000 / hz,
                    sd_other=other_wait * 1000 / hz,
                    select=rail["select"] * 1000 / hz,
                    pi=rail["pi"] * 1000 / hz,
                )
                for key in ("rpi", "atpi"):
                    if phase.get(key):
                        observed["exposure_ms"][key + "_wait"] = phase[key]["wait"] * 1000 / hz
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
