"""Sensitivity only. Use observed host counts after solving, never as policy inputs."""
import json,sys
from pathlib import Path
from codesign.tick_e2e.joint_precision import choose


def report(lane,sol,timed):
    doc=json.loads((lane/"horizon-linked/horizon_final.json").read_text())
    attention=doc["attention"]["joint"]["audit"]
    for price in (0,32,64):
        rows=[dict(r) for r in attention["rows"]]
        i,status=choose(rows,{**attention["prices"],"PI_SP_conflict":price},0.5)
        assert status=="OPTIMAL"
        print("Q,K hypothetical PI/SP pair cost",price,rows[i]["issues"],rows[i]["wall"])
        if price==0:
            assert all(rows[i]["issues"])
        if price==64:
            assert not any(rows[i]["issues"])
    service={}
    footprints=json.loads((timed/"fixed-slots/SCALE-INTERVALS.json").read_text())["packets"]
    for key,batch in doc["experts"].items():
        for idx,w in enumerate(batch["waves"]):
            role="gate" if not idx else ("down_q4" if key=="4.3" else "down_half")
            shape=footprints[dict(gate="q4",down_q4="d4",down_half="d6")[role]]
            n=w["traffic"]["pi_calls"]
            assert shape["valid"]*n==w["traffic"]["valid_bytes"]
            assert shape["backing"]*n==w["traffic"]["pi_bytes"]
            assert service.setdefault(role,w["service"])==w["service"]
    aggregate=json.loads((timed/"fixed-slots/JOINT-TRACE-SCORE.json").read_text())
    phase=next(iter(aggregate["traced"]["captures"].values()))["result"]["phases"][3]
    for role in ("gate","down"):
        op=phase["operators"][role]
        print("TBJT phase 3 mean PI / outside-reader ticks",role,
              op["pi"]/op["reads"],(op["wall"]-op["reader"])/op["reads"])
    print("Exposure sensitivity in modeled ticks. No measured overlap credit.")
    log=(sol/"horizon-expert-host-final-early/expert-host.log").read_text().splitlines()
    for r in log:
        if not r.startswith("HOST,XPI,"):
            continue
        counts={k:int(v) for k,v in (part.split("=") for part in r.split(",")[2:])}
        edges=[]
        for role,v in service.items():
            groups,t=divmod(counts[role],len(v))
            assert not t
            edges.extend([(nxt[0],current[2]) for current,nxt in zip(v,v[1:])]*groups)
        assert len(edges)==counts["overlap"]
        print("phase / early / gap fractions 0,25,50,100%",counts["i"],len(edges),
              [sum(min(pi,gap*k//4) for pi,gap in edges) for k in (0,1,2,4)])


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
