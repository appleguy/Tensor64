"""V6-derived mixed V8 link candidates and TBJT Q timing sensitivity."""
from dataclasses import replace,asdict
from pathlib import Path
import json,sys
import attention_v8 as av
import joint_v8 as v
from active_experts import REVISION,BLOB
from weight_pair import Q4
from codesign.tick_e2e import joint_homes as h, joint_guest as j
from codesign.tick_e2e.joint_precision import Access,Geometry,Precision,choose

def link(path):
    nm={}
    for line in path.read_text().splitlines():
        row=line.split()
        if len(row)==4:
            addr,size=(int(x,16) for x in row[:2])
            nm[row[-1]]=(addr,addr+size)
        if len(row)==3 and row[2]=="tb_pk_q4_start":
            base=int(row[0],16)
        if len(row)==3 and row[2]=="tb_pk_q4_end":
            nm["code"]=(base,int(row[0],16))
    return nm


def observed(timed):
    data=json.loads((timed/"fixed-slots/JOINT-TRACE-SCORE.json").read_text())
    cap,=data["traced"]["captures"].values()
    events=cap["result"]["phases"][3]["trace"]
    q=[r for r in events if r["role"]==0 and r["layer"]==0]
    project,=[r for r in q if r["kind"]=="PROJECT"]
    pi=[r for r in q if r["kind"]=="PI_ISSUE_TO_OBSERVED_IDLE"]
    assert len(pi)==2 and pi[1]["done"] and pi[1]["start"]<project["start"]<project["end"]<pi[1]["end"]
    dma=[r for r in q if r["kind"].startswith("SP_DMA_")]
    folds=[r for r in q if r["kind"]=="CPU_REDUCE"]
    assert len(dma)==53 and len(folds)==24
    loader = []
    roles = {0:"q", 1:"k", 2:"v", 3:"o"}
    hardware = [r for r in events if r["layer"] == 0 and r["role"] in roles]
    for transfer in (r for r in hardware if r["kind"] == "PI_ISSUE_TO_OBSERVED_IDLE"):
        key = ("role", "layer", "job", "part", "slot", "bytes")
        matching = [r for r in hardware if all(r[k] == transfer[k] for k in key)]
        cache, = [r for r in matching if r["kind"] == "CACHE_WBINV"]
        issue, = [r for r in matching if r["kind"] == "CPU_ISSUE"]
        if not cache["start"] < cache["end"] <= issue["start"] == transfer["start"] < issue["end"] <= transfer["end"]:
            raise ValueError("inconsistent resident PI loader brackets")
        loader.append(dict(layer=transfer["layer"], role=roles[transfer["role"]],
                           job=transfer["job"], bytes=transfer["bytes"],
                           cache=cache["end"]-cache["start"],
                           pre_issue=issue["start"]-cache["start"],
                           issue_inside_pi=issue["end"]-issue["start"]))
    return cap["rom"],project,pi,dma,folds,loader


def activity(nm,sample,maintenance,*,output=None,upload=True):
    # Replay Q0's observed subintervals inside the candidate Tick consumer.
    # Subsequent packets reuse the profile without the cold code upload.
    _,project,_,dma,folds,loader=sample
    caches = {(r["layer"],r["role"],r["job"],r["bytes"]):r["cache"] for r in loader}
    def events(w,p,detail):
        placed={r.id:r for r in p.reservations}
        addr=lambda name:nm[name][0]
        for n,t in enumerate(p.transfers):
            base=placed[t.ram].address
            launch=p.witness[t.events["pi_issue"]]
            use=p.witness[t.consumers[0]]
            ready=p.witness[t.events["ram_ready"]]
            release=p.witness[t.events["ram_release"]]
            post=p.witness[t.id+".post"]
            assert post.end<=launch.start and launch.end<=ready.end<=use.start<use.end<=release.start
            # Scoped cache maintenance is a subset of the priced CPU post.
            # Outside those samples the aggregate setup has no such split.
            cache_end = post.end
            cache = caches.get((t.band.layer,t.band.role,n,t.band.pi_bytes))
            if cache is not None:
                cache_end = post.start + cache
                assert cache_end <= post.end
            yield Access(post.start,cache_end,maintenance,base,t.band.pi_bytes)
            yield Access(launch.start,launch.end,"PI",base,t.band.pi_bytes)
            def at(tick):
                return use.start+(tick-project["start"])*(use.end-use.start)//(project["end"]-project["start"])
            def span(r,op,address,size):
                b,e=at(r["start"]),at(r["end"])
                assert use.start<=b<e<=release.start
                return Access(b,e,op,address,size)
            dest=(addr("tile")+2*768*4 if output is None else output)+t.band.row*4
            assert dest+256<=nm["tile"][1]
            yield Access(use.start,use.start+1,"I",addr("tb_pk_project"),4)
            yield Access(use.start,use.start+1,"W",dest,256)
            yield Access(use.start,use.start+1,"flush",addr("raw"),64)
            slab=tile=0
            for r in dma:
                size=r["bytes"]
                if size in (512,16):
                    if n or not upload:
                        continue
                    target=addr("code" if size==512 else "q4_constants")
                elif size==528:
                    target=addr("projection_input")+slab*size
                    slab+=1
                elif size==1152:
                    target=base+tile*1184
                    tile+=1
                else:
                    assert size==64 and r["kind"]=="SP_DMA_OUT"
                    target=addr("raw")
                a=span(r,"SP",target,size)
                yield a
                if size==64:
                    yield Access(a.end,a.end+1,"invalidate",target,size)
            assert tile*1184==t.band.valid_bytes and slab==3
            for r in folds:
                i=r["part"]
                # Function entry lines only. Operand order follows reduce, not a PC trace.
                yield span(r,"I",addr("reduce"),4)
                yield span(r,"R",addr("projection_input")+1632+(i//8)*4,4)
                yield span(r,"R",base+i*1184+1152,32)
                yield span(r,"R",addr("raw"),64)
                yield span(r,"W",dest+(i%8)*32,32)
    return events


def resident_attention_prices(phase,matrices,proxy,loader):
    costs = av.prices(phase,matrices,proxy)
    observed = {(r["layer"],r["role"],r["job"],r["bytes"]):r["pre_issue"] for r in loader}
    # CPU_ISSUE starts inside the PI envelope. Separately charge only the
    # preceding CPU post and leave the serial PI price intact.
    bands = ((band.layer,band.role,i,band.pi_bytes)
             for matrix in matrices for i,(band,_) in enumerate(matrix))
    return [(observed.get(key,post),pi,join,use)
            for key,(post,pi,join,use) in zip(bands,costs,strict=True)]


def inputs(timed,nm,cfg,*,decision=None):
    doc=v.desc.default() if decision is None else decision.description
    matrices=(av.catalog(doc) if decision is None else
              v.desc.attention_catalog(doc,*decision.attention_cart))
    first=matrices[0]
    if decision is None:
        score=json.loads((timed/"fixed-slots/JOINT-ATTENTION-SCORE.json").read_text())
        serial=score["serial"]["captures"]["joint-attention-serial"]["result"]["phases"][3]
    else:
        serial=decision.attention_phase
    sample=observed(timed)
    prices=resident_attention_prices(serial,matrices,av.project_ticks(timed),sample[-1])[:len(first)]
    first_time=sample[1]["end"]-sample[1]["start"]
    post,pi,join,_=prices[0]
    prices[0]=(post,pi,join,first_time)
    arena=nm["jp_landing_arena"]
    cap=nm["hp_second"][1]-nm["hp_second"][0]
    ram=(nm["buffer"][0],nm["buffer"][0]+cap)
    if decision is None:
        assert ram[1]<=nm["buffer"][1] and arena[0]==nm["hp_second"][0]
        envelopes=(ram,arena)
        layouts=tuple((f"hp+{x:#x}",(ram,(arena[0]+x,arena[0]+x+cap))) for x in cfg["offsets"])
    else:
        envelopes,layouts=decision.landings(nm)
    names=("tile","projection_input","raw","scratch","head_scores","packed_sp","code",
           "q4_constants","tb_pk_project","reduce","jv_step","project_matrix")
    homes=[h.Home(k,nm[k][0],nm[k][1]-nm[k][0],(nm[k][0],),kind="code"
                if k in ("tb_pk_project","reduce","jv_step","project_matrix") else "data") for k in names]
    # No static link symbol may intrude into the private envelope or buffer prefix.
    for k,(lo,hi) in nm.items():
        if k not in ("hp_second","jp_landing_arena","buffer") and hi>lo:
            if any(lo<b and a<hi for a,b in (arena,ram)):
                raise ValueError("linked exclusion "+k)
    w=av.wave(first,prices,layouts[0][1],description=doc)
    spec=Precision(Geometry(**cfg["geometry"]),envelopes,layouts,activity(nm,sample,cfg["maintenance"]),
                   cfg["prices"],cfg["seconds"],((0,0),)*len(envelopes))
    program=h.Program("linked",(),(),((),)*len(w.requests))
    return w,homes,program,spec,sample,prices


def compile_layout(timed,linkfile,cfg,out):
    nm=link(linkfile)
    w,homes,program,spec,sample,prices=inputs(timed,nm,cfg)
    detail,plan=h.select(w,homes,(program,),precision=spec)
    audit=detail["precision"]
    rows=audit["rows"]
    idx=audit["index"]
    def summary(r):
        m=r["metrics"]
        return (r["label"],r["early"],r["delta"],*(m.get(k,0) for k in
              ("D_miss","writeback","PI_rows","SP_rows","row_change","PI_SP_conflict","CPU_PI_conflict")))
    print("chosen",summary(rows[idx]),audit["status"])
    for r in rows[::2]:
        print(*summary(r))
    if out is None:
        return
    assert rows[idx]["early"] and rows[0]["early"]
    receipt,=json.loads((timed/"fixed-slots/DOWN-ACTIVE-SCORE.json").read_text())["captures"].values()
    head=v.head(receipt["result"]["phases"][2],2)
    choices=[("control",0),("selected",idx)]
    audit["sensitivity"]={}
    for tag,adjust in cfg.get("sensitivity",{}).items():
        trial=[dict(r) for r in rows]
        weights={**spec.prices,**adjust}
        index,status=choose(trial,weights,spec.seconds)
        audit["sensitivity"][tag]=dict(index=index,status=status,prices=weights,
                delta=trial[index]["delta"],initial_choice=trial[idx]["delta"])
        print(tag,status,summary(trial[index]))
        if tag in cfg.get("emit",()):
            if not trial[index]["early"]:
                raise ValueError("this matched guest requires early Q")
            choices.append((tag,index))
    for name,index in choices:
        row=rows[index]
        ram=row["windows"]
        resident=replace(head,grants={**head.grants,"rdram":v.grant(ram)})
        hp=j.plan(resident,refine=False)[0]
        landing=ram[1]
        qwave=replace(w,grants={**w.grants,"rdram":v.grant(ram)})
        qp=j.plan(qwave,refine=False)[0]
        q=j.emit(qwave,qp)
        assert q==detail["actions"] and qp.result.makespan==row["wall"]
        data=dict(schema="tick-precision-v1",model="V6",revision=REVISION,image=v.PACKED_HASH,
                  q4=Q4,q8=BLOB,status="link_candidate",candidate=row["label"],
                  homes=dict(jp_landing_arena=nm["jp_landing_arena"],hp_second=landing),
                  actions=j.emit(resident,hp),q_actions=q)
        with (out/f"precision_{name}.json").open("x") as f:
            json.dump(data,f)
    audit.update(configuration=cfg,q_service=prices,trace=sample[:3],loader=sample[-1],linked={k:nm[k] for k in
                 ("buffer","hp_second","jp_landing_arena",*(home.name for home in homes))})
    with (out/"precision_witness.json").open("x") as f:
        json.dump(audit,f,indent=2)


if __name__=="__main__":
    compile_layout(Path(sys.argv[1]),Path(sys.argv[2]),json.loads(Path(sys.argv[3]).read_text()),
                   Path(sys.argv[4]) if len(sys.argv)>4 else None)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
