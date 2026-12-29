"""Check live permission effects in the common emitted reader and Tick."""
from pathlib import Path
import sys,json
import fill_replay as f
import joint_prompt_v8 as jp
from prompt_v8 import prompt_workload,cv


def main(lane,timed,archive,out):
    cfg=f.reader_configuration(lane,out)
    src=f.guest.build.HERE/"native.c"
    native=f.guest.variant(src,f.guest.build.source(src),**cfg)
    prices=json.loads((lane/"fill_prices.json").read_text())
    schedule=f.fill.load(lane/"fill_early.inc")
    slots,starts=cfg["placement"]
    tables=[dict(t,size=slots[starts[i]][1]) for i,t in enumerate(prices["layers"])]
    b10=prompt_workload("b10")
    assert b10==json.loads((out/"prompt_workload.json").read_text())
    assert tuple(b10["input_ids"])==jp.B10.prompt and b10["cap"]==jp.B10.cap
    assert b10["input_ids"]==json.loads(archive.read_text())["cases"]["b10"]["input_ids"]
    short=timed/"staged-resident-b10/b10-frequency/SIM-SCORE.json"
    results={}
    for name,receipt,feed,n in (
        ("b10",f.capture(short),*f.b10(archive,short)),
        ("b18",f.capture(timed/"fixed-slots/JOINT-GUEST-SCORE.json"),
         f.ahead.feed(timed/"staged-route/SIM-ROUTES.json",timed/"staged-resident-frequency/score.json")[1],4)):
        info=prompt_workload(name)
        assert n<=info["phases"] and len(info["input_ids"])==(25 if name=="b10" else 23)
        reference=f.guest.variant(src,f.guest.build.source(src),**dict(cfg,replay_phases=n))
        base=f.host.emitted_sd(reference,feed,n,fault=False,instrument=lambda c:f.fixture(c,phases=n))
        f.check(base,cfg["placement"],n)
        results[name]={}
        for arm in ("fixed","early"):
            blob=out/("prompt_fixed.inc" if arm=="fixed" else "prompt_primary.inc")
            jp.check_selector(blob,arm)
            carry=f.carry.apply(native,f.carry.load(blob,lane/"carry_actions.inc"))
            unit=f.fill.apply(carry,schedule,"early")
            prefix=""
            tag="TBJF"
            if name=="b10":
                unit=jp.apply(unit,jp.B10,arm)
                tag=jp.TAGS[arm][0]
                assert tag==info["tags"][arm=="early"]
                prefix=unit[:unit.index("};")+2]+"\n"
            def run(fault=None):
                return f.host.emitted_sd(unit,feed,n,fault=bool(fault),
                    instrument=lambda c:prefix+f.observe(c,n,fault)).replace(tag+",","TBJC,")
            log=run().split("SD_SUCCESS",1)[0]
            assert f.ct.identities(log)==f.ct.identities(base)
            f.ct.check_carry(log,False,cfg["placement"],n,base)
            ranks=prices["primary"] if arm=="early" else [[] for _ in tables]
            model=f.score(log,receipt,tables,ranks,slots,starts)
            f.validate(log,model,tables,schedule)
            model["mock"]=f.numbers(log,"CLOCK,")
            results[name][arm]=model
            print(name,arm,model["summary"],flush=True)
            if arm=="fixed":
                assert not model["summary"]["posts"]
                for key in ("PI,","SD,","IO,"):
                    assert f.lines(log,key)==f.lines(base,key)
            elif name=="b10":
                for fault in ("sd","key","pi"):
                    assert ("replacement final PI fault retained custody" if fault=="pi" else
                            "replacement async fault retained ticket and slot") in run(fault)
                    print(fault,"retained")
        assert results[name]["fixed"]["phases"][0]==results[name]["early"]["phases"][0]
    cv.save(out/"prompt_scores.json",json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
