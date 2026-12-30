"""Exercise production inputs with no requests from the evaluation route."""
import json
from pathlib import Path
import sys

from planner_producer import TokenInputs, produce
from whole_v6 import save
import planner_build


def run(timed, lane, score, link, program, out, variant):
    mode = dict(search=dict(offsets=(0x700,0)),
                limited=dict(offsets=(0x700,),lock=True,cart_states=1,credits=1,
                             native_capacity=32768,contention=65536),
                timeout=dict(offsets=(0x700,),seconds=0))
    settings = mode[variant]
    inp = TokenInputs.deployed(timed,lane,offsets=settings.pop("offsets"),routes=())
    paths,audit = produce(inputs=inp,link=link,timed=timed,lane=lane,score=score,out=out,
                          options=dict(settings,imem_plan=program,position=23))
    assert not inp.routes
    bundle = out/"bundle.json"
    save(bundle,dict(schema="tinybrain-development-v1",strict_tickets=True,
                     inputs={k:str(v) for k,v in paths.items()}))
    summary,_ = planner_build.options(bundle)
    assert summary["planned_early_sd"]==audit["early_sd"]
    if variant=="limited":
        assert not audit["early_sd"] and audit["candidate"]=="32768/0/1"
    if variant=="timeout":
        assert audit["status"]=="UNKNOWN" and audit["split_unknown"] > 0
        assert audit["split_unknown_recovered_ticks"] > 0 and audit["early_sd"] > 0
        assert audit["split_feasible"] == audit["split_unknown_gap_bound"] == 0
    save(out/"search.json",audit)
    print(json.dumps(audit,sort_keys=True))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:-1]),sys.argv[-1])

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
