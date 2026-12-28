"""Isolate one real Image C status read on a still-unissued first-down fragment.

Use the fitted entry and read from the gate_check planner. Keep serial activation,
the subsequent guest transitions and all fragment dependencies in both arms.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .prep import inputs, job, check, run_layer, ticks, e


def locate(layer, mark):
    rank, start, end = mark
    prior = max(k for k,t in enumerate(layer.reference) if t[1] <= start)
    issue, = [k for k, a in enumerate(layer.actions) if a[0] == 3 and
              layer.fragments[a[1]][4:6] == (rank,888*512)]
    a = layer.actions[prior+1]
    offset = start-layer.reference[prior][1]
    check(layer.actions[prior][0] == 1 and 0 <= offset < offset+end-start <=
          (a[6] if a[0]==2 else a[2]), "prep not bounded by fixed actions")
    if issue > prior:
        need = layer.fragments[layer.actions[issue][1]][2]
        sent = sum(x[5] for x in layer.actions[:prior+1] if x[0]==0)
        check(issue==prior+2 and a[0]==2 and a[4]==need and need<=sent,
              "pending piece not next or not posted")
    return prior, issue, offset


def read_cost():
    clock = e.p.trial.fit(e.p.STATE["range_ledger"],continuous=True)
    gap = clock.gap("gate","read_consume")
    width = clock.read["consume"]
    return ticks(gap), ticks(gap+width)-ticks(gap)


def probe(layer, marks, cost):
    entry,width = cost
    actions, ref = list(layer.actions), list(layer.reference)
    shifted = []
    count = delay = 0
    for mark in marks:
        rank,start,end = mark
        j,issue,before = locate(layer,mark)
        if issue > j:
            k = j+1+count
            begin = start+delay+entry
            delay += entry+width
            a = list(actions[k])
            a[2] -= before
            a[6] -= before
            check(a[2]>=a[6]>=end-start,"dropped activation before idle")
            actions[k] = tuple(a)
            actions.insert(k,(1,0,before+entry,width,0,0,0,0,0,0,0))
            ref[k:] = [(begin,begin+width)]+[(s+entry+width,t+entry+width) for s,t in ref[k:]]
            count += 1
        shifted.append((rank,start+delay,end+delay))
    return replace(layer,actions=tuple(actions),reference=tuple(ref)),shifted,count


def cases(root,enabled):
    cost = None
    for policy,i,layer,marks in inputs(root):
        n = 0
        if enabled:
            if cost is None:
                cost = read_cost()
            layer,marks,n = probe(layer,marks,cost)
        yield policy,i,layer,marks,n


def bound(build,policy,layer,count):
    return job(build,policy+("_gate" if count else ""),layer)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("build",type=Path)
    args = parser.parse_args()
    work = [bound(args.build.resolve(),policy,layer,n)
            for policy,_,layer,_,n in cases(args.root.resolve(),True) if n]
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok = list(pool.map(lambda a: run_layer(*a),work))
    check(all(ok),"invalid gate read replay")


if __name__=="__main__":
    cli()
