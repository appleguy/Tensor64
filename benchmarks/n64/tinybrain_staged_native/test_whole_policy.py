"""Producer regression at the linked entry, with independent call and action checks."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from whole_v6 import wp, hv, v


def load(p):
    return json.loads(p.read_text())


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("invalid admission accepted")


def actions(g):
    live = {}
    ready = set()
    pi = None
    used = []
    issued = set()
    for j,op,c,r in g["actions"]:
        assert 0 <= j < len(g["requests"])
        if op == "SD_ISSUE":
            assert pi is None and j not in issued
            issued.add(j)
        elif op == "SD_READY":
            assert pi is None and j in issued and j not in ready
            ready.add(j)
        elif op == "PI_ISSUE":
            assert pi is None and r not in live
            if g["mode"] in ("serial","miss"):
                assert j in ready
            pi = (j,c,r)
            live[r] = j
        elif op == "PI_JOIN_RESTORE":
            assert pi == (j,c,r)
            pi = None
        elif op == "USE":
            assert live[r] == j and (not pi or pi[0]!=j)
            used.append(j)
        elif op == "RELEASE":
            assert j in used and live.pop(r)==j
        else:
            raise AssertionError(op)
    assert not live and not pi and used==list(range(len(g["requests"])))


def run(folder, old, lowering):
    plan = load(folder/"policy.json")
    trials = load(folder/"trials.json")
    assert trials["_timeout"]["status"]=="UNKNOWN" and trials["_timeout"]["index"]==0
    assert trials["_serial"]["selected"]!=trials["reference"]["selected"]
    assert trials["_tight"]["selected"]!=trials["reference"]["selected"]
    groups = {g["id"]:g for g in plan["groups"]}
    assert len(groups)==len(plan["groups"])
    req = [r["id"] for g in groups.values() for r in g["requests"]]
    assert len(req)==len(set(req))
    for g in groups.values():
        actions(g)
    for step in plan["sequence"]:
        if "call" in step:
            assert step["call"] in groups
            continue
        layer = step["layer"]
        live = tuple(range(step["count"]))
        misses = list(wp.expand(step,live,{(layer+1,0)}))
        hits = list(wp.expand(step,live,{(layer,0)}))
        assert misses[0][1]==step["on_miss"][0] and hits[0][1]==step["on_ready"][0]
        assert misses[1:]==hits[len(step["on_ready"]):]
        rejects(lambda:list(wp.expand(step,[0]*step["count"],set())))
    rejects(lambda:wp.pipeline([wp.Branch(0,"unobserved",("a",),("b",),1,(1,))]))
    rejects(lambda:list(wp.cuts(0,1,512,511)))
    assert list(wp.cuts(511,2,512,512))==[(0,0,511,1,1),(1,1,0,1,1)]
    desc = v.desc.load_description(old/"description_v8.json")
    mixed = load(folder/"decision.json")
    dense = load(folder/"decision_waves.json")
    for a,b in zip((g for g in groups.values() if g["kind"]=="dense"),dense["waves"],strict=True):
        assert a["actions"]==b["actions"]
    import joint_whole_schedule as reader
    import joint_ring_v8 as ring
    mapping = SimpleNamespace(slots=[SimpleNamespace(allocation=r["allocation"])
                                      for r in plan["placement"]["slots"]])
    pages,_ = ring.check_cart((Path(v.__file__).resolve().parent.parent/
                               "tinybrain"/"v8_image_c_roll.h").read_text(),mapping)
    nm = (lowering/"final.nm").read_text()
    linked = hv.pv.link(lowering/"final.nm")
    assert tuple(mixed["layout"][1])==linked["hp_second"]
    assert mixed["layout"][0][0]==linked["buffer"][0]
    for suffix in ("","_tight","_serial"):
        doc = load(folder/("whole_compact"+suffix+".json"))
        for g in doc["groups"]:
            actions(g)
        if not suffix:
            assert all(g==groups[g["id"]] for g in doc["groups"] if not g.get("bootstrap"))
        source,expert,start,cap = reader.load(doc,mixed,desc,pages)
        reader.verify_link(nm,start,cap)
        assert source and expert["layers"]
        bad = next(g for g in doc["groups"] if g["role"]=="router")
        bad["requests"][-1]["offset"] -= 1
        rejects(lambda:reader.load(doc,mixed,desc,pages))
    print("PASS",len(groups),"groups",len(req),"conditional requests",len(dense["waves"]),"dense waves")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
