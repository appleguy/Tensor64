"""Observe the emitted C dispatch, replay its effective choices with Tick."""
from pathlib import Path
from types import SimpleNamespace
import json, os, re, sys, tempfile

import joint_guest_build as guest
import joint_guest_test as host
import joint_carry_v8 as carry
import joint_carry_test as ct
import joint_fill_v8 as fill
from joint_fill_test import fixture
from joint_placement_test import b10, lines, numbers, check
from carry_replay import score, capture, ahead
from carry_v8 import save
from resident_frequency_build import edit


def observe(source,n,fault):
    source=fixture(source,fill_on=True,phases=n,fault=fault)
    marker="    return rc ? JG_FAULT : JG_DONE;\n}\n\nstatic const void *jv_read"
    return edit(source,marker,r'''    if (jv.fill && !rc)
        printf("ACT,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u\n",
               rh.phase,jv.layer,jv.expert,jv.kind,a->opcode,a->request,
               a->cart,a->ram,jv.wanted,sectors);
'''+marker)


def templates(schedule):
    codes="SD_ISSUE SD_READY PI_ISSUE PI_JOIN_RESTORE USE RELEASE".split()
    result={}
    for name,body in re.findall(r"jf_(\w+)\[\] = \{(.*?)\};",schedule,re.S):
        result[name]=[(codes.index(op)+1,int(r),int(c),int(d))
                      for r,op,c,d in re.findall(r"\{(\d+), JG_(\w+), (\d+), (\d+), 0\}",body)]
    assert [len(result[k]) for k in ("gate","down_half","down_q4")]==[96,72,72]
    return result


def validate(log,model,prices,schedule):
    tables=templates(schedule)
    acts=iter(numbers(log,"ACT,"))
    counts=lines(log,"HOST,FILL,")
    total=0
    for p,receipt in zip(model["phases"],counts,strict=True):
        posts=0
        masks=[]
        for wave in p["waves"]:
            mask=lambda owners:sum(1<<e for e in owners if e!=24)
            masks.append([mask(wave[k]) for k in ("demand","prior","next")])
            if p["phase"]==1:
                continue
            for old,new in zip(wave["prior"],wave["next"],strict=True):
                if old==new:
                    continue
                layer=wave["layer"]
                assert old not in wave["demand"] and new in wave["demand"]
                size=prices[layer]["size"]
                for kind,name,sectors in ((1,"gate",56),(2,"down_half",53) if size==784384
                                          else (2,"down_q4",37)):
                    for expected in tables[name]:
                        phase,l,e,k,op,r,c,d,wanted,s=next(acts)
                        assert (phase,l,e,k,s)==(p["phase"],layer,new,kind,sectors)
                        assert (op,r,c,d)==expected and r==c and d==0
                        if op==1 and r!=wanted:
                            assert r==wanted+1 and r>0
                            posts+=1
        fields={k:int(v) for k,v in (f.split("=") for f in receipt.split(",")[2:])}
        assert fields==dict(i=p["phase"],groups=p["replacements"],submit=posts,ready=posts,claim=posts)
        p.update(posts=posts,masks_demand_prior_next=masks)
        total+=posts
    assert next(acts,None) is None
    model["summary"]["posts"]=total


def reader_configuration(lane,out):
    os.environ["TMPDIR"]=str(out.resolve())
    host.tempfile=SimpleNamespace(TemporaryDirectory=lambda prefix,dir:
                                  tempfile.TemporaryDirectory(prefix=prefix,dir=out))
    core=guest.build.CORE
    return guest.configuration(SimpleNamespace(
        policy=lane/"multi_policy.inc",template=lane/"ahead_policy.inc",
        down_policy=lane/"down_policy.inc",head_policy=lane/"head_pi_policy.inc",
        producer_evidence=lane/"multi_actions.json",transport=core/"v8_image_c_ahead.h",
        controller=core/"v8_image_c_head_pi.h",abi=lane/"joint_guest.h",
        actions=lane/"joint_actions.inc",head_grants=2,placement=lane/"placement.json",
        placement_policy=lane/"placement_policy.inc"))


def main(lane,timed,archive,out):
    cfg=reader_configuration(lane,out)
    unit=guest.build.HERE/"native.c"
    prices=json.loads((out/"fill_prices.json").read_text())
    short=timed/"staged-resident-b10/b10-frequency/SIM-SCORE.json"
    report={}
    for name,receipt,feed,n in (
        ("b18",capture(timed/"fixed-slots/JOINT-GUEST-SCORE.json"),
         ahead.feed(timed/"staged-route/SIM-ROUTES.json",timed/"staged-resident-frequency/score.json")[1],4),
        ("b10",capture(short),*b10(archive,short))):
        native=guest.variant(unit,guest.build.source(unit),**dict(cfg,replay_phases=n))
        reference=host.emitted_sd(native,feed,n,fault=False,instrument=lambda c:fixture(c,phases=n))
        check(reference,cfg["placement"],n)
        report[name]={}
        for label in ("fixed","serial","early","limited","repriced"):
            policy=out/"fill_repriced.inc" if label=="repriced" else lane/f"carry_{'fixed' if label=='fixed' else 'policy'}.inc"
            mode="serial" if label in ("fixed","serial") else "early"
            kind="limited" if label=="limited" else mode
            schedule=fill.load(out/f"fill_{kind}.inc")
            applied=carry.apply(native,carry.load(policy,lane/"carry_actions.inc"))
            emitted=fill.apply(applied,schedule,mode)
            def run(fault=None):
                return host.emitted_sd(emitted,feed,n,fault=bool(fault),
                       instrument=lambda c:observe(c,n,fault)).replace("TBJE,","TBJC,").replace("TBJF,","TBJC,")
            log=run().split("SD_SUCCESS",1)[0]
            assert ct.identities(reference)==ct.identities(log)
            ct.check_carry(log,False,cfg["placement"],n,reference)
            if label=="serial":
                control=log
            if label in ("early","limited"):
                for tag in ("TBJC,WAVE,","PI,","SD,","IO,","LEASE,","HOST,JOINT,"):
                    assert lines(control,tag)==lines(log,tag),tag
            if label=="early" and name=="b18":
                for fault in ("sd","key","pi"):
                    assert ("replacement final PI fault retained custody" if fault=="pi" else
                            "replacement async fault retained ticket and slot") in run(fault)
                    print("custody passed",fault)
            order=prices["order" if label=="repriced" else "primary"]
            if label=="fixed":
                order=[[] for _ in order]
            tables=[]
            slots,starts=cfg["placement"]
            for layer,t in enumerate(prices["layers"]):
                size=slots[starts[layer]][1]
                cost=prices["evidence"][str(size)][kind]["ticks"]
                if kind!="limited":
                    field="fill" if kind=="early" else "serial_fill"
                    assert all(row[field]==cost for row in t["trials"])
                tables.append(dict(t,size=size,trials=[dict(row,fill=cost) for row in t["trials"]]))
            model=score(log,receipt,tables,order,slots,starts)
            validate(log,model,tables,schedule)
            model["mock"]=numbers(log,"CLOCK,")
            print(name,label,model["summary"],flush=True)
            report[name][label]=model
    save(out/"fill_scores.json",json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
