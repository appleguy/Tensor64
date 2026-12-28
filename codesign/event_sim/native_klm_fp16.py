"""Sensitivity of the c128 KLM schedule to V6's scalar FP16 K/V reader.

The linked normal-half instruction counts are not measured wall times.
Full-precision attention replaces, rather than supplements, the RSP price.
"""
import argparse
from dataclasses import replace
import json
from math import ceil
from pathlib import Path
import sys

from .native_klm_curve import replay as base_replay
from .resource_dag import Task, schedule_tasks


def inputs():
    from .native_klm import RECIPES, PROPOSALS, STRICT, SURFACE
    from .native_klm_curve import templates
    from .projection_tick import PI_SETUP_US, TICK_HZ
    from .v6_trace import HALF_QK_CYCLES, HALF_AV_CYCLES

    packet = templates(dict(RECIPES, S6_early4=PROPOSALS["S6_early4"],
                            S5_early4=PROPOSALS["S5_early4"]))
    samples = Path(__file__).resolve().parents[1] / "tick_e2e" / "softmax_weight_calibration.json"
    packet.update(qk=HALF_QK_CYCLES, av=HALF_AV_CYCLES, pi_setup=ceil(PI_SETUP_US*TICK_HZ/1e6),
                  strict=STRICT, second_surface=SURFACE, softmax=json.loads(samples.read_text())["cases"])
    return packet


def visit(a, live):
    """Logical storage, conversions and bytes read, including the current KV pair."""
    n, h, k, dim = min(live, a["span"]), a["heads"], a["kv_heads"], a["head_dim"]
    assert h % k == 0 and dim == 64
    group = h // k
    macs = h * dim * n
    return dict(span=n, heads=h, kv_heads=k, queries_per_kv=group,
                qk_macs=macs, av_macs=macs, max_exp_calls=h*n,
                append_bytes=4*k*dim, per_query_read_bytes=4*macs,
                grouped_read_bytes=4*n*k*dim, avoided_decodes=2*n*(h-k)*dim,
                scalar_score_bytes=4*n, group_score_bytes=4*n*group,
                group_accumulator_bytes=4*group, group_q_or_out_bytes=4*dim*group)


def ledger(visits, n):
    rows = [visit(a, n) for a in visits]
    sums = {key: sum(row[key] for row in rows) for key in (
        "qk_macs", "av_macs", "max_exp_calls", "append_bytes", "per_query_read_bytes",
        "grouped_read_bytes", "avoided_decodes")}
    sums["peak_scores_plus_acc_bytes"] = max(r["group_score_bytes"] + r["group_accumulator_bytes"]
                                             for r in rows)
    return dict(visits=rows, **sums)


def dot_ticks(packet, a, live, *, uniform=None, saved_decode=0, read_rate=None):
    """Two CPU cycles per Count. The final unpaired V row uses its single-row path."""
    row = visit(a, live)
    n, lanes = row["span"], row["heads"] * a["head_dim"]
    if uniform is None:
        qk = packet["qk"] * n
        av = packet["av"] * (n - n % 2) + 24 * (n % 2)
    else:
        qk = av = uniform * n
    saved = saved_decode * row["avoided_decodes"] / 2
    # One possible extra cold pass per distinct half, separate from CPU issue.
    refill = 0 if read_rate is None else row["grouped_read_bytes"] / 2 / read_rate * packet["tick_hz"]/1e6
    return tuple(ceil((cycles * lanes - saved)/2 + refill) for cycles in (qk, av))


def softmax_ticks(sample, a, live):
    n = min(live, a["span"])
    actual = {point["n"]: point["measured_ticks"] for point in sample["heldout"]}
    ticks = actual.get(n, sample["intercept_ticks"] + sample["ticks_per_key"] * n)
    return ceil(ticks * a["heads"])


def host_issue(tasks, setup):
    """Move the existing aggregate PI setup to CPU issue. No second setup fee."""
    for t in tasks:
        if t.name.endswith(".pi"):
            assert t.resources == ("pi",) and t.ticks > setup
            launch = t.name + ".issue"
            yield Task(launch, setup, ("cpu", "pi"), t.depends_on)
            yield replace(t, ticks=t.ticks - setup, depends_on=(launch,))
        else:
            yield t


def scalar_case(packet, source, *, softmax=None, block_host=False, lengths=None, **cost):
    layers = source["attention"]
    varying = dict(source["varying"])
    # Share the table for visits with the same attention geometry.
    tables = {}
    for node, a in layers.items():
        key = tuple(sorted(a.items()))
        if key not in tables:
            points = lengths or range(1, packet["context"]+1)
            dots = [dot_ticks(packet, a, pos, **cost) for pos in points]
            stages = dict(qk=[dot[0] for dot in dots], av=[dot[1] for dot in dots])
            if softmax:
                stages["softmax"] = [softmax_ticks(packet["softmax"][softmax], a, pos)
                                     for pos in points]
            tables[key] = stages
        for stage, rates in tables[key].items():
            varying[node+"."+stage] = rates
    if lengths:
        restricted = {name: [ticks[pos-1] for pos in lengths] for name, ticks in source["varying"].items()
                      if name.endswith(".rows") or (not softmax and name.endswith(".softmax"))}
        varying.update(restricted)
    jobs = []
    for raw in source["tasks"]:
        t = Task(**raw) if isinstance(raw, dict) else raw
        if t.name.endswith((".qk", ".av")):
            assert t.name.rsplit(".", 1)[0] in layers
            t = replace(t, resources=("cpu",))
        else:
            t = replace(t, resources=tuple(t.resources))
        jobs.append(t)
    if block_host:
        jobs = list(host_issue(jobs, packet["pi_setup"]))
    return dict(source, varying=varying, tasks=jobs)


def _point(case, packet, i):
    tasks = [replace(t, ticks=case["varying"][t.name][i]) if t.name in case["varying"] else t
             for t in case["tasks"]]
    return schedule_tasks(tasks, packet["resources"]).makespan_ticks * 1000 / packet["tick_hz"]


def sensitivity(packet, source):
    lengths = [32, 64, 96, 128]
    variants = dict(launch_locked=dict(block_host=True), grouped_save10=dict(saved_decode=10),
                    one_cold_pass=dict(read_rate=38.70), g3_peaky=dict(softmax="peaky_random"),
                    g3_smooth=dict(softmax="smooth_worst"), normal_math_only=dict(uniform=8))
    sampled = {}
    for name, costs in variants.items():
        variant = scalar_case(packet, source, lengths=lengths, **costs)
        sampled[name] = {pos: _point(variant, packet, i) for i, pos in enumerate(lengths)}
    # Boundary for one common effective scalar cycle/MAC price, including conversion.
    base = scalar_case(packet, source, lengths=[128])
    full = source["attention"]

    def at(cycles):
        values = dict(base["varying"])
        for node, attrs in full.items():
            q, v = dot_ticks(packet, attrs, 128, uniform=cycles)
            values[node+".qk"], values[node+".av"] = [q], [v]
        return _point(dict(base, varying=values), packet, 0)

    low, high = 0, 32
    assert at(low) < 1000 < at(high)
    for _ in range(10):
        mid = (low + high) / 2
        if at(mid) <= 1000:
            low = mid
        else:
            high = mid
    sampled["one_second_boundary"] = dict(cycles_low=low, cycles_high=high,
                                           ms_low=at(low), ms_high=at(high))
    return sampled


def run(packet):
    n = packet["context"]
    output = {k: v for k, v in packet.items() if k in ("context", "resources", "tick_hz")}
    output["cases"] = {}
    details = {}
    for name, base in packet["cases"].items():
        visits = list(base["attention"].values())
        footprint = ledger(visits, n)
        delta = sum(2*a["kv_heads"]*a["span"]*(a["head_dim"]-2) for a in visits)
        active = scalar_case(packet, base)
        active.update(rdram_bytes=base["rdram_bytes"]+delta)
        output["cases"][name] = active
        q, v = map(sum, zip(*(dot_ticks(packet, a, n) for a in visits)))
        details[name] = dict(at_capacity=footprint, extra_ram=delta,
                             strict_free=packet["strict"]-packet["second_surface"]-active["rdram_bytes"],
                             qk_ms=q*1000/packet["tick_hz"], av_ms=v*1000/packet["tick_hz"],
                             sensitivity=sensitivity(packet, base))
    result = base_replay(output)
    for name, row in result["cases"].items():
        row.update(details[name])
    v6 = dict(span=n, heads=12, kv_heads=4, head_dim=64)
    k, v = dot_ticks(packet, v6, n)
    result.update(v6_reference=dict(**ledger([v6]*12, n), qk_av_ms=12*(k+v)*1000/packet["tick_hz"]),
                  costs=dict(qk_cycles=packet["qk"], av_pair_cycles=2*packet["av"],
                             av_odd_cycles=24, pi_setup_count=packet["pi_setup"]),
                  scope="CPU normal-half QK/AV occupancy, same softmax and append. No measured FP16 kernel.")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    data = json.load(sys.stdin) if args.replay else inputs()
    print(json.dumps(data if args.prepare else run(data)))
