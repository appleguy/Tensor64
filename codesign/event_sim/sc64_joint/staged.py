"""Replay the exact b01 A12 slots and paired, fixed-address demand recuts.

The only endpoint under test is the first after a 611-sector staged hot
prefix. The ordinary ledger consumes a fully materialized schedule before
any Verilator tasks start. Follow hints are forbidden.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .. import v6_consumer_pack as pack
from . import prefetch
from .ledger import check, run_layer, ticks

BASE = "aligned-fused"
NEW = "stage611"
# (exclusive sector end, release A-C at the physical HEAD too)
CUTS = {"legacy666": (666, False), "ready666": (666, True), "ready722": (722, True)}


def legacy(layer, base):
    """Retain A–C's logical guard on the twelfth band at physical end 666.

    Keep D's original physical rule. No other action, delay, endpoint,
    polling group, release fence or consumer order changes.
    """
    old, actions, fragments = {}, [], []
    for i, (p,q) in enumerate(zip(layer.fragments,base.fragments,strict=True)):
        if p[4] < 3 and p[2] != q[2]:
            check(p[5] in (312576,312832) and p[2]+1 == q[2] and
                  p[:2]+p[3:] == q[:2]+q[3:], "unexpected HEAD intervention")
            old[i] = q[2]
            p = q
        fragments.append(p)
    for a in layer.actions:
        if a[0] == 3 and a[1] in old:
            a = (*a[:4],old[a[1]],*a[5:])
        actions.append(a)
    return replace(layer,fragments=tuple(fragments),actions=tuple(actions))


def invariant(layer):
    return (layer.cursor, layer.bundle, layer.early, layer.descriptors[:layer.early],
            tuple(p[:2]+p[3:] for p in layer.fragments),
            tuple(a[1:2]+a[4:] for a in layer.actions if a[0] == 0),
            tuple(a for a in layer.actions[:next(i for i,a in enumerate(layer.actions) if a[0]==2)+1]))


def match(layer, other, end):
    check(invariant(layer) == invariant(other), "changed data, fence or early PI")
    changed = set()
    for j, (base, new) in enumerate(zip(layer.descriptors, other.descriptors, strict=True)):
        if j in changed:
            continue
        if base[0] == pack.SCRATCH+611*512 and base[1] == 25:
            b, c = layer.descriptors[j+1], other.descriptors[j+1]
            check((new[:3], c[:3]) ==
                  ((base[0], end-611, base[2]),
                   (pack.SCRATCH+end*512, b[1]-(end-636), base[2]+end-611)),
                  "changed SD coverage")
            changed.update((j,j+1))
        else:
            check(base == new, "unexpected descriptor recut")
    check(bool(changed) == bool(layer.number), "missing staged read")


def bind_cases(root, policies):
    tasks, baseline = {}, {}
    for policy, i, source, row, trace in prefetch.inputs(root, slots=True):
        layer = prefetch.prefetch(source, row, trace)
        duration = ticks(int(row["early_endpoints"][-1]-row["reader"]))
        if policy == NEW:
            baseline[i] = layer
            if not i:
                check(layer == tasks[BASE,0][0], "common first layer differs")
                continue
            previous = tasks[BASE,i][0]
            check(layer.cursor == previous.cursor and layer.bundle == previous.bundle and
                  tuple(p for p in layer.fragments if p[4] == 4) ==
                  tuple(p for p in previous.fragments if p[4] == 4) and
                  prefetch.source_spans((p[3],p[1]) for p in layer.fragments if p[4] != 4) ==
                  prefetch.source_spans((p[3],p[1]) for p in previous.fragments if p[4] != 4),
                  "changed workload")
        tasks[policy,i] = layer, duration
    if set(policies).intersection(CUTS):
        for policy, i, source, row, trace in prefetch.inputs(root, first=True):
            layer = prefetch.prefetch(source, row, trace)
            if not i or policy == NEW:
                check(layer == baseline[i], "mismatched first-cut control")
                continue
            tag = {"finish12":"ready666", "finish13":"ready722"}[policy]
            match(baseline[i], layer, CUTS[tag][0])
            tasks[tag,i] = layer, tasks[NEW,i][1]
            if tag == "ready666":
                tasks["legacy666",i] = legacy(layer,baseline[i]), tasks[NEW,i][1]
    return {(tag,i): value for (tag,i),value in tasks.items() if tag in policies}


def job(build, policy, layer):
    return build, "slots_"+policy, layer, "off"


def options(description, *, output=False):
    parser = argparse.ArgumentParser(description=description)
    for name in (("root", "build", "out") if output else ("root", "build")):
        parser.add_argument(name, type=Path)
    options = (BASE,NEW,*CUTS)
    parser.add_argument("--policies", nargs="+", choices=options, default=options)
    return parser.parse_args()


def cli():
    args = options(__doc__)
    build = args.build.resolve()
    tasks = bind_cases(args.root.resolve(), args.policies)
    work = [job(build,tag,layer) for (tag,i),(layer,_) in tasks.items()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok = list(pool.map(lambda a: run_layer(*a), work))
    check(all(ok), "active replay failed")


if __name__ == "__main__":
    cli()
