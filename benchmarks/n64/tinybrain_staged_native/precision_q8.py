"""Original V6 Q8_0, host-only sector spans and PI into relative lanes."""
from pathlib import Path
import json,subprocess,sys
from active_experts import MODEL,BLOB,REVISION
from codesign.tick_e2e import joint_homes as h,joint_guest as j,joint_residency as jr
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.joint_precision import Geometry,Precision,Access
from joint_v8 import workload,grant

def compile_host(cfg):
    hdr=Path(__file__).with_name("precision_header.py")
    meta=json.loads(subprocess.check_output(["fleet-ssh","flux",f"python3 -B - {MODEL} {BLOB}"],
                      input=hdr.read_bytes()))
    assert meta["dims"]==[768,768] and meta["kind"]==8
    # Link offsets only. Never supply decoded routes to this dense compile.
    ram_start,ram_size=cfg["q8_ram"]
    buffer,buffer_size=cfg["buffer"]
    cols=meta["dims"][0]
    n=64*cols//32*34
    req,carry,objects,catalog=[],[],[],[]
    setup,prices,bindings={},{},{}
    def price(v):
        return Quantity(v,"cp0_tick","model","host-only launch/join=1, PI/compute=one tick per byte")
    for i in range(2):
        k=f"q{i}"
        offset=meta["offset"]+i*n
        sector,residual=divmod(offset,512)
        sectors=(n+residual+511)//512
        size=sectors*512
        assert offset+n<=meta["file_bytes"]
        objects.append(dict(name=meta["name"],row=i*64,rows=64,cols=cols,offset=offset,
                       valid_bytes=n,sector=sector,sectors=sectors,padded_bytes=size,pi_offset=residual,
                       pi_bytes=size,pi_source_offset=0,assembly_skip=512*i,assembly_bytes=size-512*i))
        band=jr.Band(k,BLOB,0,0,"q",64*i,sector*512,sector,sectors,size,n,0)
        start=i*size
        catalog.append((start,start+size))
        carry.append(jr.Resident("cart",band,start,k+".host",k+".staged"))
        user=k+".consume"
        req.append(jr.Request(k,band,"route",(user,),price(1),price(size),price(1)))
        prices[user]=price(size-512*i)
        setup[k]=price(1)
        bindings[user]=objects[-1]
    model=workload("q8.first",req,prices,bindings)
    program=h.Program("host",(),(),((),()))
    arms={}
    assert buffer_size==sum(p['assembly_bytes'] for p in objects) and ram_size==2*65536
    for name,count in (("one",1),("two",2)):
        ram=tuple((i*65536,(i+1)*65536) for i in range(count))
        windows=tuple((a+ram_start,b+ram_start) for a,b in ram)
        wave=j.Wave(model,tuple(req),dict(cart=grant(catalog),rdram=grant(windows)),tuple(carry),
                    jr.Policy(mode="fixed",keep=tuple(("cart",r.id) for r in req)),
                    frozenset([req[-1].id]),setup)
        def trace(w,p,d):
            placed={r.id:r for r in p.reservations}
            for t in p.transfers:
                span=p.witness[t.events["pi_issue"]]
                address=placed[t.ram].address
                yield Access(span.start,span.end,"PI",address,t.band.pi_bytes)
                # The consumer assembles the ordinary 128-row buffer, including
                # the reader's retained boundary sector. Arithmetic follows later.
                user=t.consumers[0]
                use=p.witness[user]
                skip=bindings[user]["assembly_skip"]
                pos=buffer+(size if skip else 0)
                for off in range(0,bindings[user]["assembly_bytes"],64):
                    # Host memcpy order is unknown. Model a cacheable 64-byte chunk.
                    yield Access(use.start+off,use.start+off+32,"R",address+skip+off,64)
                    yield Access(use.start+off+32,use.start+off+64,"W",pos+off,64)
        spec=Precision(Geometry(**cfg["geometry"]),windows,((name,windows),),trace,
                       cfg["prices"],cfg["seconds"],((0,0),)*count)
        out,p=h.select(wave,(h.Home("buffer",buffer,buffer_size,(buffer,),64),),
                       (program,),precision=spec)
        assert p.traffic.pi_bytes==2*size and p.traffic.sd_calls==0
        arms[name]=dict(actions=out["actions"],ram=ram,cart=catalog,precision=out['precision'])
    assert arms["one"]["actions"]!=arms["two"]["actions"]
    return dict(schema="tick-precision-v1",model="V6",revision=REVISION,image=BLOB,
                status="host_only",tensor=meta,packets=objects,arms=arms,
                host_config=cfg,path=str(MODEL))

if __name__=="__main__":
    result=compile_host(json.loads(Path(sys.argv[1]).read_text()))
    with Path(sys.argv[2]).open("x") as f:
        json.dump(result,f,indent=2)
    print(result['packets'], {k:x['actions'] for k,x in result['arms'].items()})
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
