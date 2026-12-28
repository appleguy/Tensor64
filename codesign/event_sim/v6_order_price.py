"""Pair measured lookup and logical-plane costs on the two V8 rank fixtures.

The paired delta is new minus old. Only the portion outside separately timed
PI issue and visible waits is a candidate fee for the existing bus calendar.
Use the outer difference as a sensitivity, never add it to the local fee.
"""
import json
from math import ceil
import sys

from .v6_stream_price import C, HZ, deltas, validated

Q4 = "v6-rank-transition"
Q6 = "v6-logical-order"
IDENTITY = (0, 1, 2, 3)


def elapsed(start, stop):
    return (stop - start) & 0xffffffff


def unpack(order):
    out = tuple((order >> (2 * i)) & 3 for i in IDENTITY)
    if sorted(out) != list(IDENTITY):
        raise ValueError("not a permutation")
    return out


def q4_row(c):
    ranks = c["ranks"]
    service = unpack(c["order"])
    keys = (4, 18, 17, 11)
    pi = [p for r in ranks for p in (r["gate_pi"], r["down_pi"])]
    if (tuple(r["logical"] for r in ranks) != service or
            [r["key"] for r in ranks] != [keys[i] for i in service] or
            any((p["bytes"], p["key"]) != (28416 if i%2 == 0 else 18944, keys[service[i//2]])
                for i, p in enumerate(pi))):
        raise ValueError("inconsistent logical Q4 output or PI ownership")
    spans = {}
    for name, a, b in (("gate", "gate_start", "gate_end"),
                       ("down", "down_start", "stage_start"),
                       ("terminal", "terminal_start", "terminal_end")):
        spans[name] = sum(elapsed(r[a], r[b]) for r in ranks)
    for n, r in enumerate(ranks[:-1]):
        # Debit the next gate at its outgoing terminal, not twice under its own rank.
        g = ranks[n+1]["gate_pi"]
        t = elapsed(r["terminal_start"], r["terminal_end"])
        if not (elapsed(g["len_hi"], r["terminal_start"]) + t +
                elapsed(r["terminal_end"], g["join_lo"]) ==
                elapsed(g["len_hi"], g["join_lo"]) < 2**31):
            raise ValueError("next gate does not bracket the terminal work")
    wall = c["total"]
    s = c["stamp"]
    lookup = elapsed(s["start"], s["select_end"])
    combine = elapsed(s["combine_start"], s["end"])
    if (wall, lookup, combine) != (elapsed(s["start"], s["end"]), c["select"], c["combine"]):
        raise ValueError("Q4 wall or selector mismatch")
    issue = sum(p["launch"] for p in pi)
    join = sum(p["visible_wait"] for p in pi)
    local = wall - issue - join
    residual = local - lookup - combine - sum(spans.values())
    if residual < 0:
        raise ValueError("overlapping Q4 intervals")
    out = dict(id=c["id"], arm=c["arm"], total=wall, lookup=lookup, combine=combine,
               issue=issue, join=join, excluding_pi=local, nonselect=local-lookup,
               work=sum(spans.values()), control_and_cache=residual, **spans)
    for i in (1, 2):
        # B55→B56 and B83→B84. Stop at the actual first idle observation.
        r, g = ranks[i], ranks[i+1]["gate_pi"]
        tag = "b"+str(28*i+27)
        out[tag+"_to_idle"] = elapsed(r["down_pi"]["issue"], g["join_hi"])
        out[tag+"_gate_wait"] = g["visible_wait"]
        out[tag+"_terminal"] = elapsed(r["terminal_start"], r["terminal_end"])
        out[tag+"_gate_busy"] = int(bool(g["first"] & 3))
    return out


def q6_row(c):
    if (c["part"]["req"] != 48 or c["part"]["bytes"] != 48*26880 or
            c["excluding_pi"] != c["total"] - c["issue"] - c["join"] or
            sum(c[k] for k in ("lookup","dispatch","exec_other","upkeep","combine","end_tail"))
            != c["excluding_pi"]):
        raise ValueError("Q6 time or request mismatch")
    out = {k: c[k] for k in ("id","arm","total","lookup","dispatch","issue","join",
                             "wire_busy","exec_other","upkeep","combine","end_tail","excluding_pi")}
    out["nonselect"] = out["excluding_pi"]-out["lookup"]
    out["pointer"] = out["lookup"]+out["dispatch"]
    return out


def comparisons(rows, q4):
    terms = [k for k in rows[0] if k not in ("id","arm")]
    if q4:
        # Compare within each mirrored triple. Show the first code-cold
        # control both included and excluded. Data lines are cold every time.
        triples = ((0,1,2), (5,4,3), (6,7,8), (11,10,9))
        return {key: deltas(rows, terms, [(t[new],t[old]) for t in triples],
                             skip=int(old == 0))
                for key,new,old in (("lookup",2,0), ("indexed",1,0), ("order",2,1))}
    result = {}
    for start, mode in zip(range(0,32,8), ("sc","sw","ac","aw"), strict=True):
        pairs = [(i+1,i) if rows[i]["arm"]=="o" else (i,i+1) for i in range(start,start+8,2)]
        result[mode] = deltas(rows, terms, pairs, skip=0)
    return result


def quote(group, pointer):
    # Keep the observed signed deltas. A faster fixture does not generate
    # free cycles for unrelated layers. At least the lookup itself is paid.
    def fee(stats):
        return max(0, ceil(stats[pointer]), ceil(stats["excluding_pi"]))
    high = {name: bounds[1] for name,bounds in group["ranges"].items()}
    return dict(nominal=fee(group["median"]), high=fee(high),
                outer=max(0,ceil(group["median"]["total"])),
                selector=max(0,ceil(group["median"][pointer])))


def score(receipt):
    target, r = validated(receipt)
    q4 = target == Q4
    if target not in (Q4,Q6):
        raise ValueError("not a rank control")
    prefix, arms = ("V6RT","cxddxccxddxc") if q4 else ("V6LO","ollolool"*4)
    if (r["mode"]!="image_c" or r["units"]!="Count" or r["boot"]["cases"]!=len(arms)
            or r["terminal"]!=f"{prefix},END,mode=image_c,cases={len(arms)},errors=0,restored=1"):
        raise ValueError("unmatched physical terminal")
    rows = []
    for i,(arm,c) in enumerate(zip(arms,r["cases"],strict=True)):
        expect = (180 if q4 else 99) if arm in "dl" else 228
        if ((c["id"],c["arm"],c["order"]) != (i,arm,expect)
                or c["check"]["ok"]!=1 or any(v for k,v in c["check"].items() if k.endswith("_bad"))
                or (not q4 and c["pi"]+c["cache"]!=("sc","sw","ac","aw")[i//8])):
            raise ValueError("wrong ordered result or case")
        rows.append(q4_row(c) if q4 else q6_row(c))
    estimates = comparisons(rows,q4)
    if q4:
        changed = quote(estimates["lookup"],"lookup")
        same = quote(estimates["indexed"],"lookup")
    else:
        changed = quote(estimates["ac"],"pointer")
        # No Q6 indexed-identity control. Report that gap, using the same
        # aggregate allowance on unchanged ranks as a conservative proxy.
        same = changed
    metrics = dict(cases=len(rows), requests=8 if q4 else 48,
                   pi_bytes=(28416+18944)*4 if q4 else 26880*48,
                   plane_bytes=4*768*4, extra_copy_bytes=0)
    for name,g in estimates.items():
        for field,value in g["median"].items():
            metrics[name+"_"+field+"_delta"] = value
        metrics[name+"_outer_ms"] = g["median"]["total"]/C
        metrics[name+"_all_outer"] = g["all_median"]["total"]
        metrics[name+"_all_local"] = g["all_median"]["excluding_pi"]
    metrics.update({"changed_"+k:v for k,v in changed.items()})
    metrics.update({"unchanged_"+k:v for k,v in same.items()})
    return dict(target=target, rom_zhash=receipt["rom_zhash"], hz=HZ, evidence="MEASURED-PHYS",
                delta="candidate minus control in Count", rows=rows, pairs=estimates, metrics=metrics,
                transfer_assumption=dict(changed=changed, unchanged=same, identity_proxy=not q4))


if __name__ == "__main__":
    json.dump(score(json.load(sys.stdin)), sys.stdout, indent=2, allow_nan=False)
    print()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.159
