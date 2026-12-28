"""Compare legal CPU release points without changing S5 attention arithmetic."""
import argparse
from dataclasses import replace
import json
import sys

from .native_klm_attention import policy
from .native_klm_controller import inputs as controller_inputs, with_rsp
from .native_klm_fp16 import dot_ticks
from .native_klm_margin import host_case, witness
from .resource_dag import Task


def inputs(doc):
    p = controller_inputs(doc)
    p["cases"] = {k:v for k,v in p["cases"].items()
                  if k in ("kv2_1024","kv4_1024","gate_kv2_1024","gate_kv4_1024",
                           "full_kv4_512","full_gate_kv4_512")}
    return p


def split(total, k, index):
    return total*(index+1)//k - total*index//k


def group_steps(p, a, live, total_softmax, saving, tile):
    """Visit each KV group once. Only complete pairs can end an interior V tile."""
    h, k = a["heads"], a["kv_heads"]
    width = h//k
    n = min(a["span"], live)
    if tile is not None and (tile < 2 or tile % 2):
        raise ValueError("keep even internal cuts for paired AV")
    count = tile or n
    dots = [(0,0)] + [dot_ticks(p, a, end, saved_decode=saving)
                      for end in range(count,n,count)]
    dots.append(dot_ticks(p, a, n, saved_decode=saving))
    for group in range(k):
        for op, index in (("qk",0), ("av",1)):
            if op == "av":
                for q in range(group*width, (group+1)*width):
                    yield ("softmax", q, 0, n, split(total_softmax,h,q), False)
            for i in range(1,len(dots)):
                before, after = dots[i-1][index], dots[i][index]
                ticks = split(after,k,group)-split(before,k,group)
                yield (op,group,(i-1)*count,min(n,i*count),ticks,i<len(dots)-1)


def interleave(p, src, live, saving, tile, check, *, launch=112, plain=None):
    if plain is None:
        plain = policy(p, src, grouped=True, saving=saving, issue=False)
    jobs = []
    by_name = {t.name:t for t in plain["tasks"]}
    added = 0
    for task in plain["tasks"]:
        if task.name.endswith((".av",".softmax")):
            continue
        if not task.name.endswith(".qk"):
            if task.name in plain["varying"]:
                task = replace(task, ticks=plain["varying"][task.name][live-1])
            jobs.append(task)
            continue
        node = task.name.removesuffix(".qk")
        assert tuple(by_name[node+".softmax"].depends_on) == (task.name,)
        assert tuple(by_name[node+".av"].depends_on) == (node+".softmax",)
        a = src["attention"][node]
        costs = {op:plain["varying"][node+"."+op][live-1] for op in ("qk","softmax","av")}
        steps = list(group_steps(p, a, live, costs["softmax"], saving, tile))
        deps = task.depends_on
        for i,(op,g,lo,hi,ticks,extra) in enumerate(steps):
            name = f"{node}.{op}.{g}.{lo}_{hi}" if i < len(steps)-1 else node+".av"
            costs[op] -= ticks
            added += int(extra)
            jobs.append(Task(name, ticks + (check if extra else 0), ("cpu",), deps))
            deps = (name,)
        assert not any(costs.values())
    # All varying durations have now been fixed at the specified live row.
    c = host_case(dict(plain, tasks=jobs, varying={}), p["pi_setup"], per_head=False)
    return with_rsp(c, launch=launch, priority=True), added


def score(p, case, live, checks=0, tariff=0):
    w = witness(p, case, live)
    return dict(ms=w["makespan_ms"], cpu=w["service_ms"]["cpu"],
                pi=w["service_ms"]["pi"], rsp=w["service_ms"]["rsp"],
                checks=checks, check_ms=checks*tariff*1000/p["tick_hz"],
                join_sum_ms=w["wait_sum_ms"], join_max_ms=w["longest_wait_ms"])


def run(p):
    cases = {}
    for key, src in p["cases"].items():
        results = {}
        for saving in (5,10):
            stage = with_rsp(policy(p, src, grouped=True, saving=saving), priority=True)
            rows = {}
            for pos in (32,77,128):
                ref = score(p,stage,pos)
                group, n = interleave(p,src,pos,saving,None,0)
                assert n == 0
                row = dict(stages=ref, group=score(p,group,pos))
                for size, cost in ((32,38),(16,38),(8,38),(16,112),(16,284)):
                    case, n = interleave(p,src,pos,saving,size,cost)
                    row[f"tile{size}_c{cost}"] = score(p,case,pos,n,cost)
                for obs in row.values():
                    assert obs["pi"] == ref["pi"] and obs["rsp"] == ref["rsp"]
                    assert abs(obs["cpu"] - ref["cpu"] - obs["check_ms"]) < 1e-8
                    obs["delta_ms"] = obs["ms"]-ref["ms"]
                rows[pos] = row
            results[saving] = rows
        cases[key] = results
    return dict(evidence="SIM-UNVALIDATED", cases=cases,
                scope="Complete each KV group before the next. Per head softmax. Extra CPU "
                      "charge at interior history cuts. RSP dispatch 112 Count, priority after PI. "
                      "5 or 10 saved clocks per duplicate decode. No new device or quality run.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    data = json.load(sys.stdin)
    if not args.replay:
        data = inputs(data)
    print(json.dumps(data if args.prepare else run(data)))
