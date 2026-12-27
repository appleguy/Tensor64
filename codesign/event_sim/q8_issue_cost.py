"""Price signed Q8 issue savings using frozen physical fixtures and schedules."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from . import haidass_buffers as haidass
from .image_c_sd_resident_history import hot_chain_cases, resident_head
from .projection_tick import projection
from .public_tick import describe
from .tinybrain_v6 import LAYERS, TICK_HZ, W8_MMAC_S, body_plan
from .v6_rate_frontier import ms
from .v6_schedule import profiles, replay

RSP_HZ = 62_500_000
DELTAS = (40, 80, 120, 160)
PI_RATES = (49.33, 51.5)
# The accepted cold fixture uses an aligned scratch region. Absolute cart
# addresses are immaterial to this replay once page cuts have been preserved.
SCRATCH = 0x02D20000


def issue_count(clocks, calls):
    return clocks * calls * TICK_HZ / RSP_HZ


def ready_at(part, rate, *, probe=None):
    """Estimate completion within the guest's PI status bracket."""
    start = part.get("len_lo", part.get("start"))
    join = part["join_lo"]
    status = part.get("join_status", part.get("status"))
    busy = status & 3
    earliest = join if busy else part["launch_hi"]
    latest = part.get("join_hi", part.get("end")) if busy else join
    if probe is not None:
        latest = min(latest, probe)
    if earliest > latest:
        raise ValueError("empty PI completion interval")
    if rate is None:
        return latest
    return min(latest, max(earliest, start + part["bytes"] * TICK_HZ / (rate * 1e6)))


def exposed_change(old_join, new_join, old_ready, new_ready):
    """Change in exposed PI time while retaining the post-compute join offset."""
    return max(0, new_ready - new_join) - max(0, old_ready - old_join)


def head_delta(case, clocks, rate, *, retime):
    """Advance the consumer and replay one recorded head handoff at a time."""
    probes = {p["band"]: p for p in case["probes"]}
    bands = case["bands"]
    total = sum(issue_count(clocks, b["tile"]["launches"]) for b in bands)
    misses = 0
    for prior, band in zip(bands, bands[1:]):
        saving = issue_count(clocks, prior["tile"]["launches"])
        last = band["parts"][-1]
        ready = ready_at(last, rate)
        new_ready = ready
        if len(band["parts"]) == 2:
            first, second = band["parts"]
            probe = probes[band["band"]]
            if probe["result"] != "hit":
                raise ValueError("expected the all-hit adjusted head")
            first_ready = ready_at(first, rate, probe=probe["lo"])
            new_probe = probe["lo"] - issue_count(clocks, probe["tile"])
            if retime:
                new_probe = max(new_probe, first_ready)
            # The whole recorded checkpoint has to fit in the consumer.
            compute_end = prior["compute_hi"] - saving
            probe_end = new_probe + probe["hi"] - probe["lo"]
            if new_probe >= first_ready and probe_end <= compute_end:
                new_ready += new_probe - probe["lo"]
            else:
                misses += 1
                # Move the original ACK and launch out of the consumer once.
                # Keep the probe bookkeeping, launch offset and suffix service.
                moved = first["wait"] + second["launch"]
                saving += moved
                total += moved
                new_ready += max(compute_end - moved, first_ready) - probe["lo"]
        total -= exposed_change(last["join_lo"], last["join_lo"] - saving, ready, new_ready)
    return dict(saved_ms=ms(total), missed_checkpoints=misses)


def hot_delta(case, clocks, rate):
    spans = {span["band"]: span for span in case["consumer_spans"]}
    carried = [t for t in case["transfers"] if "nested_band" in t]
    if len({t["nested_band"] for t in carried}) != len(carried):
        raise ValueError("expected at most one carried part per expert band")
    total = sum(issue_count(clocks, s["calls"]) for s in spans.values())
    for part in carried:
        saving = issue_count(clocks, spans[part["nested_band"]]["calls"])
        ready = ready_at(part, rate)
        total -= exposed_change(part["join_lo"], part["join_lo"] - saving, ready, ready)
    return ms(total * LAYERS)


def v6_cost(head, hot, cold, watch):
    head_wall = resident_head(head)
    hot_wall = hot_chain_cases(hot)
    heads = [c for c in head["cases"] if c["mode"] == "adjusted"]
    hots = [c for c in hot["cases"] if c["arm"] == "resident"]
    colds = [c for c in cold["cases"] if c["arm"] == "resident"]
    head_calls = sum(b["tile"]["launches"] for b in heads[0]["bands"])
    band_calls = tuple(s["calls"] for s in hots[0]["consumer_spans"])
    expert_calls = sum(band_calls) * LAYERS
    if head_calls != 12000 or expert_calls != 27648:
        raise ValueError("different signed Q8 workload")

    consumer = Counter()
    for case in hots:
        for span in case["consumer_spans"]:
            consumer["expert_" + span["role"]] += span["count"] * LAYERS / len(hots)
    consumer["head"] = head["adjusted"]["compute_without_probe"]
    for span in body_plan(128, "image_c", W8_MMAC_S).spans:
        if "rsp" in span.resources:
            name = "body_qk_av" if span.name in ("qk", "av") else "body_qkvo"
            consumer[name] += (span.end - span.start) * LAYERS

    sources = [(0, 0)] * 4
    services = profiles(watch, cold)
    cold_cases = [replay(service, sources, SCRATCH, redispatch=True)["count"] for service in services]
    rows = {}
    for clocks in DELTAS:
        cold_results = []
        for service, base in zip(services, cold_cases, strict=True):
            shortened = tuple(n - issue_count(clocks, calls) for n, calls in
                              zip(service.consumer, band_calls, strict=True))
            faster = replay(replace(service, consumer=shortened), sources, SCRATCH,
                            redispatch=True)["count"]
            cold_results.append(ms((base["wall"] - faster["wall"]) * LAYERS))
        rows[clocks] = dict(
            isolated_head_ms=ms(issue_count(clocks, head_calls)),
            isolated_experts_ms=ms(issue_count(clocks, expert_calls)),
            hot_experts_ms_by_rate={rate: [hot_delta(c, clocks, rate) for c in hots]
                                    for rate in PI_RATES},
            hot_experts_ms_late_pi=[hot_delta(c, clocks, None) for c in hots],
            cold_experts_ms_12x=cold_results,
            head={policy: {rate: [head_delta(c, clocks, rate, retime=policy == "retime")
                                  for c in heads] for rate in PI_RATES}
                  for policy in ("fixed", "retime")},
        )
    return dict(
        consumer_ms={key: ms(n) for key, n in consumer.most_common()},
        head_calls=head_calls, expert_calls=expert_calls,
        head_bracket_ms=ms(head["adjusted"]["compute"]),
        head_pi_bytes=sum(p["bytes"] for b in heads[0]["bands"] for p in b["parts"]),
        expert_pi_bytes=sum(t["bytes"] for t in hots[0]["transfers"]) * LAYERS,
        head_wall_ms={key: ms(cost["total"]) for key, cost in head_wall.items()},
        hot_wall_ms_12x={key: ms((value["prefix"][-1] + value["setup"]) * LAYERS)
                         for key, value in hot_wall.items()},
        cold_wall_ms=[ms(c["total_count"]) for c in colds],
        cold_replay_wall_ms=[ms(c["wall"]) for c in cold_cases],
        cold_real_control_ms=ms(mean(c["total_count"] for c in cold["cases"] if c["arm"] == "tile")
                                - mean(c["total_count"] for c in colds)),
        deltas=rows,
    )


def haidass_cost(data, selection):
    """Reprice the two archived placements, with no new placement scan."""
    graph, _, memory = describe("haidass", 128, 8)
    families = {}
    for node, attrs in graph.nodes(data=True):
        if attrs["op"] == "CausalAttention":
            families[node] = "body_qk_av"
        elif attrs["op"] == "Gemm":
            weight, _, _ = projection(graph, node)
            if weight == "vocab":
                families[node] = "head"
            elif weight == "ngram.project.weight":
                families[node] = "w4_ngram"
            elif weight.endswith((".gate_up.weight", ".down.weight")):
                families[node] = "w4_ffn"
            elif weight.endswith((".qkv.weight", ".o.weight")):
                families[node] = "w4_qkvo"
            else:
                raise ValueError(f"unrecognized Haidass projection {weight}")

    pad = -memory["cart_fixed_bytes"] % 512
    result = {}
    for name in ("strict_held", "strict_split"):
        study = selection["studies"][name]
        winner = study["selected"]
        template, = [t for t in data["templates"] if t["capacity"] == study["capacity"] and
                     all(t["layout"][k] == winner["layout"][k] for k in ("ring_bytes", "streamed_head"))]
        mapping = haidass.build(template, study["limit"], winner["origin_slots"],
                                winner["bank"] // 1024, pad, winner["map"])
        slots = winner["slots"]
        layout, transfers, batches = haidass.geometry(mapping, slots)
        fit, _ = haidass.whole_slabs(layout, transfers, study["limit"], slots)
        base = haidass.tasks(template)
        adjusted, _ = haidass.physical(base, layout, transfers, fit, memory["cart_fixed_bytes"] + pad)
        batches = haidass.lookup_fence(base, batches)
        control, _ = haidass.price(adjusted, batches, layout, transfers, slots, "early", witness=True)
        if control != winner["priced"]["early"] or fit["offsets"] != winner["offsets"]:
            raise ValueError("archived placement did not reproduce")

        sums, head_tasks = Counter(), set()
        for task in adjusted:
            if "rsp" in task.resources:
                family = families[task.name.split(".")[0]]
                sums[family] += task.ticks
                if family == "head":
                    head_tasks.add(task.name)
        head_pi = {task.removesuffix("rsp") + "pi" for task in head_tasks}
        head_pi_bytes = sum(transfers[k]["size"] for k in head_pi)
        if len(head_tasks) != 288 or head_pi_bytes != 288 * 128 * (512 + 4):
            raise ValueError("expected the tied 512-wide W8 head")
        calls = 32  # 128 rows * (512/32) groups, divided into eight-block units.
        deltas = {}
        for clocks in DELTAS:
            saving = int(issue_count(clocks, calls))
            faster = [replace(t, ticks=t.ticks - saving) if t.name in head_tasks else t for t in adjusted]
            priced, _ = haidass.price(faster, batches, layout, transfers, slots, "early", witness=True)
            deltas[clocks] = dict(isolated_head_ms=ms(saving * len(head_tasks)),
                                  coupled_ms=ms(control["ticks"] - priced["ticks"]))
        result[name] = dict(consumer_ms={k: ms(v) for k, v in sums.most_common()},
                            head_pi_bytes=head_pi_bytes,
                            head_pi_ms=ms(sum(t.ticks for t in adjusted if t.name in head_pi)),
                            baseline_ms=control["ms"], deltas=deltas)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="image-c-sd-overlap specialist evidence root")
    args = parser.parse_args()
    root = args.root

    def load(path):
        return json.loads(path.read_text())

    v6 = [load(root / name / "comparison.json") for name in (
        "pi-full-resident-measured", "chain-all-hot-measured", "chain-resident-measured",
        "chain-resident-watch-measured")]
    result = dict(v6=v6_cost(*v6), haidass=haidass_cost(
        haidass.prepare(root.parent / "five-tick-20261226/dense.json"),
        load(root / "console-cycle-20261227/search/haidass/result.json")))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
