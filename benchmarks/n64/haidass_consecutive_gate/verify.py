"""Read the linked HCG image in place and match the independent decoder to job 98."""
import json
from pathlib import Path
import subprocess
import sys

from offline import CLI,PIN,ROM,SIZE

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/d) for d in ("scripts","benchmarks/n64/tinybrain","codesign/event_sim")]
import haidass_consecutive_gate_log as decoder
from codesign.event_sim import haidass_qkv_reuse as q
HERE=ROOT.parent/q.ROOT/"row-pair/active/sweep/consecutive/guest"


def linked():
    tags=("pd","prep","pair","mb")
    files=["obj/"+tag+".bin" for tag in tags]+["obj/carrier.bin",ROM]
    hashes=subprocess.check_output(CLI+["zhash",*files],text=True).splitlines()
    assert len(hashes)==6 and hashes[-1].split()[0]==PIN
    log=(HERE/"build.log").read_text()
    prior=(HERE.parents[1]/"guest/build.log").read_text()
    assert all(line in log for line in hashes) and all(line in prior for line in hashes[:-1])
    assert "words=79872,bytes=1287936,errors=0" in log and log.count("HCG,ORACLE,")==45
    # Check the four IMEM regions, the unchanged HGS ROM stream and actual
    # PI WR_LEN, SP DMA, launch and paired status accesses after linking.
    mac=r'''
import re,json
from pathlib import Path
obj=Path("obj")
rom=Path(filename).read_bytes()
assert len(rom)==size
names={l.split()[-1]:int(l.split()[0],16) for l in (obj/"cpu.nm").read_text().splitlines()
       if re.match("^[a-f0-9]{8} ",l)}
images={}
for label,length in zip(("pd","prep","pair","mb"),(1816,840,2320,1856),strict=True):
    body=(obj/(label+".bin")).read_bytes()
    assert len(body)==length and rom.count(body)==1
    assert names[label+"_end"]-names[label+"_start"]==length
    images[label]=dict(address=hex(names[label+"_start"]),offset=rom.index(body),size=length)
carrier=(obj/"carrier.bin").read_bytes()
assert rom[0x81000:0x81000+len(carrier)]==carrier
cpu=(obj/"cpu.lst").read_text()
def audit(name,items,sites):
    body=cpu.split("<"+name+">:",1)[1].split("\n\n",1)[0]
    assert cpu.count(" <"+name+">\n")==sites
    pos=0
    for entry in items:pos=body.index(entry,pos)+len(entry)
audit("four",["0xa000","ld\ta0,0(v0)","sd\ta0,0(v1)"],1)
audit("ingress",["c0_count","0xa460","sw\ta2,0(v0)","sw\tv1,4(v0)","c0_count",
                 "sw\tv1,12(v0)","c0_count","lw\tt0,16(v0)","lw\tv1,16(t2)","c0_count"],1)
audit("dispatch",["c0_count","0xa460","sw\tt1,0(v0)","sw\ta0,4(v0)","c0_count",
                  "sw\tv1,12(v0)","c0_count","lw\tv0,16(v0)","c0_count","0xa404",
                  "sw\ta3,0(t1)","sw\ta0,4(t1)","sw\tv0,8(t1)",
                  "sw\tv0,0(t1)","sw\ta1,4(t1)","sw\tv0,8(t1)",
                  "c0_count","lw\ts6,16(a3)","lw\ts5,16(v0)","c0_count","0xa408",
                  "sw\tzero,0(v0)","sw\tv0,16(a3)","c0_count","0xa460","0xa404",
                  "lw\tv0,16(t7)","lw\ta1,16(t6)","c0_count",
                  "lw\ta1,16(v0)","c0_count"],4)
print(json.dumps(dict(images=images,static_end=hex(names["__bss_end"]),cart_payload=0x81000)))
'''
    script=f"filename={ROM!r}\nsize={SIZE}\n"+mac
    return json.loads(subprocess.check_output(CLI+["python3 -B -"],input=script.encode()))


def binding(log,job,label):
    trace=job[label]["order"]
    pi=[row for row in trace if "cart" in row]
    commands=[row for row in trace if row["resource"]==["cpu","rsp"]]
    assert len(pi)==29 and len(commands)==(90 if label=="c" else 48)
    assert len([row for row in trace if row["name"].startswith("prepare@")])==(6 if label=="c" else 0)
    assert pi[9]["end"]<commands[0]["start"]
    launches={row["start"]:j for j,row in enumerate(pi[10:],10)}
    cuts=log["cuts"]
    for a,b in zip(pi,cuts,strict=True):
        assert (a["cart"],a["dest"],a["size"])==(b["original"],b["dest"],b["bytes"])
        assert b["original"]%131072==b["cart"]%131072 and b["cart"]%131072+b["bytes"]<=131072
    # Track every written byte through both wraps. Check current operands
    # while the next destination is already being overwritten by active PI.
    ring=bytearray(7466544-6962928)
    def write(k):
        item=cuts[k]
        off=item["dest"]-6962928
        count=item["bytes"]
        assert 0<=off and off+count<=len(ring)
        ring[off:off+count]=bytes([k+1])*count
    for k in range(10):write(k)
    current=10
    trace_index=0
    ends=[0,1,2,4,5,6,7,9,10,12,13,14,15,17,18,19]
    for sample in log["cases"]:
        if sample["arm"]!=label:continue
        events={(p["slab"],p["i"]):p["piece"] for p in sample["pi"]}
        assert len(events)==19
        for row,cmd in zip(commands,sample["cmds"],strict=True):
            n,i=cmd["slab"],cmd["i"]
            expected=("" if i==5 else f"g{i}@")+f"op:14.{n}.rsp"
            assert row["name"]==expected
            assert events.get((n,i))==launches.get(row["start"])
    for n in range(15):
        for i in range(0,6,2 if label=="d" and n<14 else 1):
            row=commands[trace_index]
            trace_index+=1
            k=launches.get(row["start"])
            if k is not None:
                assert k==current and pi[k]["end"]<row["end"]
                write(current)
                current+=1
            for j in range(ends[n],ends[n+1]):
                a=pi[j]["dest"]-6962928
                size=pi[j]["size"]
                assert pi[j]["end"]<=row["start"] and ring[a:a+size]==bytes([j+1])*size
    assert current==29 and all(ring)
    for j in range(19,29):
        a=pi[j]["dest"]-6962928
        assert ring[a:a+pi[j]["size"]]==bytes([j+1])*pi[j]["size"]
    return dict(commands=trace_index,active=len(launches),verified_ring=len(ring),
                no_sd=job[label]["charged"],omitted=job[label]["elapsed"]-job[label]["charged"])


def audit():
    job=json.loads((HERE/"layout.json").read_text())
    lines=[r for r in (HERE/"ares.log").read_text().splitlines() if r.startswith("HCG,")]
    log=decoder.verify(lines)
    assert not log["timing_usable"] and log["mode"]=="fallback"
    bases=[job["rows"][0]["address"]]+[v["base"] for v in job["extra"]]
    assert all(x["address"]==bases[0]+x["id"]*26880 for x in job["rows"])
    assert all(x["pitch"]==26880 for x in job["extra"])
    for i,row in enumerate(log["rows"]):
        assert row["base"]==bases[i] and row["panel"]==job["panels"][(i-1)%6]
        assert row["paired"]==job["panels"][0]+8448*(i//2)
    apps={arm:binding(log,job,arm) for arm in "cd"}
    reads=[p for c in log["cases"] for p in c["pi"]]
    commands=sum(len(c["cmds"])+len(c["prep"]) for c in log["cases"])
    assert len(reads)==266 and commands==987
    assert job["projection"]["pair_drain"]["count"]-job["projection"]["pair_mid"]["count"]==135535
    return dict(rom=ROM,bytes=SIZE,zhash=PIN,linked=linked(),mode=log["mode"],cases=len(log["cases"]),
                lines=len(lines),longest=max(map(len,lines)),launches=commands,active_reads=len(reads),
                observed_pi_last=sum(p["tail"]>0 for p in reads),binding=apps,
                checked_words=sum(c["check"]["words"] for c in log["cases"]),timing_usable=False)


if __name__=="__main__":
    proof=audit()
    (HERE/"proof.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(proof)

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.169
