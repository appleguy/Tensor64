"""Exercise the prefill adapters with real b10/b18 captures and a smaller model."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import joint_workload_v6
import whole_expert_v6 as expert
import whole_split_v6 as dense
from whole_v6 import calibrated


def read(path):
    return json.loads(path.read_text())


def dense_score(result):
    return SimpleNamespace(read_text=lambda: json.dumps(
        dict(baseline=dict(captures=dict(test=dict(result=result))))))


def checked_tasks(timed, lane, folder, result, inp, length, limit, *, infer=False):
    score = dense_score(result)
    header, base = dense.tasks(timed, lane, folder, score, limit, inputs=inp, prompt_length=1)
    _, work = dense.tasks(timed, lane, folder, score, limit, inputs=inp,
                         prompt_length=None if infer else length)
    n = inp.description["layers"]
    for (name, first, one), (name2, first2, batch) in zip(base, work, strict=True):
        assert (name, first, one.requests, one.setup, one.grants, one.policy, one.eligible) == (
            name2, first2, batch.requests, batch.setup, batch.grants, batch.policy, batch.eligible)
        layer, role = name.split(".")[1:]
        calls = 1 if role == "head" or (int(layer) == n-1 and role in ("q", "o")) else length
        for key, value in one.model.event_prices.items():
            assert batch.model.event_prices[key] == replace(value, value=value.value*calls)
    assert sum(len(w.requests) for _, _, w in work) == sum(
        result["phases"][1]["operators"][r]["reads"] for r in ("attention", "head"))
    return header, work


def checked_experts(folder, doc, phase, clocks, length, limit):
    minimum = expert.tasks(folder, doc, phase, clocks, limit, prompt_length=length)
    ceiling = expert.tasks(folder, doc, phase, clocks, limit,
                           prompt_length=length, fanout_case="full")
    assert minimum[1:] == ceiling[1:]
    found_residual = False
    for (layer, first, one), (layer2, first2, full) in zip(minimum[0], ceiling[0], strict=True):
        assert (layer, first, one.requests, one.setup) == (layer2, first2, full.requests, full.setup)
        for req in one.requests:
            user, = req.consumers
            role = req.band.role
            if role == "down" and doc["expert_layers"][layer]["group"] == "Q4":
                role = "down_q4"
            unit = clocks.get(role)
            base = one.model.event_prices[user].value
            assert one.model.bindings[user]["per_call_ticks"] == unit
            if unit is None:
                op = phase["operators"]["down" if role == "down" else "gate"]
                assert base == round((op["wall"]-op["reader"])/op["reads"])
                found_residual = True
            else:
                assert base == unit
            factor = length if unit is not None and layer < doc["layers"]-1 else 1
            assert full.model.event_prices[user].value == base*factor
    assert found_residual
    return minimum, ceiling


def checked_observed(result, prepared, length, layers):
    _, quota, _ = prepared
    counts = {}
    for row in result["waves"]:
        layer = row["layer"]
        if row["phase"] == 1 and quota.get(layer) == row["quota"]:
            counts[layer] = [n for e, n in enumerate(row["fanout"]) if row["fill"] >> e & 1]
    report = expert.observed_costs(prepared, counts, prompt_length=length, layers=layers)
    assert counts and report.keys() == counts.keys()
    assert max(report[0]["positions"], len(counts[0])) > len(counts[0])
    for layer, row in report.items():
        assert row["fills"] == len(counts[layer]) and row["positions"] == sum(counts[layer])
        pkt = [w for i, _, w in prepared[0] if i == layer]
        call = sum(unit for w in pkt for bind in w.model.bindings.values()
                   if (unit := bind["per_call_ticks"]) is not None)
        request = sum(price.value for w in pkt for u, price in w.model.event_prices.items()
                      if w.model.bindings[u]["per_call_ticks"] is None)
        assert row["per_call_ticks"] == call*sum(counts[layer])
        assert row["per_request_ticks"] == request*len(counts[layer])
    assert expert.observed_costs(prepared, {}, prompt_length=length, layers=layers) == {}
    empty = expert.observed_costs(prepared, {0: []}, prompt_length=length, layers=layers)
    assert set(empty) == {0} and not any(empty[0].values())
    try:
        expert.observed_costs(prepared, {layers-1: [2]}, prompt_length=length, layers=layers)
    except ValueError:
        pass
    else:
        raise AssertionError("final layer admitted two positions for one expert")
    return {i: row["positions"] for i, row in report.items()}


def altered(folder, scratch, inp, result):
    """Keep two actual catalog layers and shorten the physical attention span."""
    n = 2
    doc = dict(inp.description, layers=n, attention=inp.description["attention"][:n],
               expert_layers=inp.description["expert_layers"][:n])
    cold = read(folder/"whole_cold.json")
    cold["groups"] = [g for g in cold["groups"] if g["layer"] < n]
    decision = read(folder/"decision.json")
    policy = read(folder/"policy.json")
    slots = policy["placement"]
    slots["layers"] = slots["layers"][:n]
    slots["slots"] = slots["slots"][:sum(len(row["slots"]) for row in slots["layers"])]
    for name, data in (("whole_cold", cold), ("decision", decision), ("policy", policy)):
        (scratch/(name+".json")).write_text(json.dumps(data))
    attention = [r for g in cold["groups"] if g["role"] in "q k v o".split() for r in g["requests"]]
    size = sum(r["pi_bytes"] for r in attention)
    sector = doc["sector_bytes"]
    warm = inp.attention_phase
    r = dict(warm["resident_attention"], ready=len(attention), hits=len(attention), hit_bytes=size)
    warm = dict(warm, resident_attention=r, operators={**warm["operators"],
                 "attention": dict(warm["operators"]["attention"], reads=len(attention))})
    shortened = replace(inp, description=doc, attention_phase=warm,
                        attention_cart=(inp.attention_cart[0], inp.attention_cart[0]+size))
    phase = result["phases"][1]
    op = phase["operators"]["attention"]
    old_reads = op["reads"]
    priced = {k: round(op[k]*len(attention)/old_reads) for k in ("sd", "pi", "reader")}
    priced.update(reads=len(attention), sectors=size//sector)
    phase = dict(phase, operators={**phase["operators"], "attention": priced})
    return shortened, dict(phases=[None, phase])


def solve(label, header, work, minimum, ceiling, limit):
    rows, costs = dense.remote(dense.compile_rows, work, limit, 0, .25)
    plan = dict(header, chunks=rows)
    low, lo = expert.extend(plan, minimum, limit, 0, .25)
    high, hi = expert.extend(plan, ceiling, limit, 0, .25)
    for case in (low, high):
        for row in case["chunks"] + [r for g in case["experts"] for r in g["chunks"]]:
            if row["backend"] == "split":
                assert dense.split.check(row["actions"], row["count"]) == row["count"]-1
            else:
                assert row["backend"] == "compound" and not row["actions"]
    assert sum(r["control"] for r in costs) >= sum(r["selected"] for r in costs)
    print(label, len(rows), len(minimum[0]), sum(r["early"] for r in costs), lo, hi, flush=True)


def run(timed, lane, b18_plan, b18_score, b10_plan, b10_result, workload, scratch):
    capture, = read(b18_score)["baseline"]["captures"].values()
    b18 = capture["result"]
    b10 = read(b10_result)["decoded"]
    inp = dense.TokenInputs.deployed(timed, lane, routes=())
    _, clocks = calibrated(timed)
    b18_native = Path(dense.__file__).with_name("native.c").read_text()
    b18_length = len(b18_native.split("static const int prompt[]={", 1)[1].split("};", 1)[0].strip().split(","))
    b10_length = joint_workload_v6.load(workload).position
    assert (b18_length, b10_length) == (23, 25)
    for name, folder, result, length in (("b18", b18_plan, b18, b18_length),
                                         ("b10", b10_plan, b10, b10_length)):
        cold = read(folder/"whole_cold.json")
        assert dense.captured_prompt_length(result["phases"][1], cold["groups"],
                                            inp.description["layers"]) == length
        header, work = checked_tasks(timed, lane, folder, result, inp, length, 8, infer=name=="b18")
        min_, max_ = checked_experts(folder, inp.description, result["phases"][1], clocks, length, 8)
        print(name, "observed filled positions", checked_observed(result, min_, length, inp.description["layers"]),
              flush=True)
        solve(name, header, work, min_, max_, 8)
    with TemporaryDirectory(dir=scratch, prefix="two-layers-") as directory:
        folder = Path(directory)
        inp, result = altered(b18_plan, folder, inp, b18)
        header, work = checked_tasks(timed, lane, folder, result, inp, 7, 3)
        min_, max_ = checked_experts(folder, inp.description, result["phases"][1], clocks, 7, 3)
        solve("two layers, seven positions, three packets per chunk", header, work, min_, max_, 3)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

# prefill-calls · Codex GPT-6 · 01a2c575-c161-7673-b1fd-352e43d383dd
