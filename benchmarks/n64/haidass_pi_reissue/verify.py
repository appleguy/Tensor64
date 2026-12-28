"""Audit the in-place guest, host control flow and observed fallback coverage."""
import json
from pathlib import Path
import subprocess
from generate import source
from offline import CLI, HERE, PIN, ROM, SIZE

CHECK = r"""
import json,re
from pathlib import Path
rom=Path(name).read_bytes()
obj=Path('obj')
assert len(rom)==size
sym={l.split()[-1]:int(l.split()[0],16) for l in (obj/'cpu.nm').read_text().splitlines()
     if re.match('^[0-9a-f]{8} ',l)}
images={}
for section,length in [('text',3664),('data',3968)]:
    s='rsp_scaled_i4_'+section
    data=(obj/('batch.'+section)).read_bytes()
    assert sym[s+'_end']-sym[s+'_start']==length==len(data) and rom.count(data)==1
    images[section]=dict(offset=rom.index(data),address=hex(sym[s+'_start']),bytes=length)
assert '<ScaledGemv_Batch>:' in (obj/'rsp.lst').read_text()
stream=(obj/'carrier.bin').read_bytes()
assert rom[0x81000:0x81000+len(stream)]==stream
for site in sites:
    a,b=site['reads']
    assert a['cart']+a['size']==b['cart'] and b['cart']%131072==0
    assert a['dram']+a['size']==b['dram'] and a['size']+b['size']==57792
    n=a['cart']
    assert rom[n-64:n]==rom[n+57792:n+57792+64]==bytes([165])*64
    for i,y in enumerate(rom[n:n+57792]):
        x=((i+177)*0x85ebca6b)&0xffffffff
        assert y==((0xa5^(1|((x>>9)^(x>>21)^x)))&255)
cpu=(obj/'cpu.lst').read_text()
def body(key):
    return cpu.split('<'+key+'>:',1)[1].split('\n\n',1)[0]
def ordered(code,terms):
    pos=0
    for term in terms:
        pos=code.index(term,pos)+len(term)
ordered(body('issue'),['c0_count','0xa460','sw\ta2,16(v0)','sw\ta3,0(v0)','sw\ta1,4(v0)',
                      'c0_count','sw\tv1,12(v0)','c0_count','lw\tv0,16(v0)'])
b=body('schedule_batch')
ordered(b,['<issue>','c0_count','<data_cache_hit_writeback>','<data_cache_hit_writeback>',
           '<rspq_syncpoint_new>','c0_count','<rspq_flush>','c0_count','17675',
           '26706','lw\ts0,16(s3)','<rspq_syncpoint_check>','c0_count','2048',
           '<rspq_syncpoint_check>','<data_cache_hit_invalidate>','c0_count',
           '<drain>','<issue>','<drain>','26770','<issue>'])
assert b.count('<issue>')==3 and b.count('<drain>')==2
assert all(s not in b for s in ('<debugf>','<sc64aux_poll>','<dma_read>'))
print(json.dumps(dict(images=images,bss_end=hex(sym['__bss_end']),rom_geometry=True,
     issue=hex(sym['issue']),batch=hex(sym['schedule_batch']),release=hex(sym['rspq_syncpoint_check']),
     carrier_matched_bytes=2*57792,foreground_issue_sites=3)))
"""


def audit():
    files=["obj/batch.text","obj/batch.data","obj/carrier.bin",ROM]
    stamps=subprocess.check_output(CLI+["zhash",*files],text=True).splitlines()
    assert len(stamps)==len(files) and stamps[-1].split()[0]==PIN
    log=(HERE/"build.log").read_text()
    assert all(line in log for line in stamps) and "HPI,HOST,words=224,bytes=57792,reader=3,pools=2,errors=0" in log
    witnesses=json.loads((HERE.parent/"score.json").read_text())["witnesses"]
    sites=[witnesses[p] for p in ("held","split")]
    command=f"name,size,sites={ROM!r},{SIZE},{sites!r}\n"+CHECK
    proof=json.loads(subprocess.check_output(CLI+["python3 -B -"],input=command,text=True))
    branch_cmd=("export TMPDIR=\"$PWD/obj\"; cc -std=c11 -O2 -Wall -Wextra -Werror "
                "-Wno-unknown-attributes -fsanitize=address,undefined -fno-sanitize-recover=all "
                "-x c - -o obj/branches; obj/branches")
    result=subprocess.check_output(CLI+["bash","-ec",branch_cmd],input=source("branches"),text=True)
    assert result.strip()=="HPI,BRANCH,synthetic=10,moved=2,wrap=10,errors=0"
    lines=[l for l in (HERE/"ares.log").read_text().splitlines() if l.startswith("HPI,")]
    assert lines[-1]=="HPI,END,mode=fallback,cases=28,errors=0,restored=1"
    def rows(prefix):
        return [dict(k.split("=",1) for k in l.split(",")[2:])
                for l in lines if l.startswith("HPI,"+prefix+",")]
    for site, pool in zip(sites,("held","split")):
        for j, read in enumerate(site["reads"]):
            assert dict(pool=pool,piece=str(j),cart=str(read["cart"]),dest=str(read["dram"]),
                        bytes=str(read["size"])) in rows("CUT")
        for k in ("act","out","codes","scales","sums","k"):
            assert int(rows("PLAN")[0][k])==site["weight"][k]
    cases=rows("CASE")
    assert len(cases)==len(rows("CHECK"))==len(rows("PROFILE"))==28
    assert all(c["ok"]=="1" for c in rows("CHECK")+rows("PROFILE"))
    assert len(rows("PI"))==56 and len(rows("POLL"))==sum(int(v["polls"]) for v in cases)
    assert "".join(c["arm"] for c in cases)==rows("PLAN")[0]["arms"]*2
    return dict(rom=ROM,bytes=SIZE,zhash=PIN,linked=proof,host=result.strip(),fallback=dict(
        cases=len(cases),moved=sum(int(c["moved"]) for c in cases),polls=len(rows("POLL")),
        max_characters=max(map(len,lines)),rows=len(lines),terminal=lines[-1]))


if __name__=="__main__":
    proof=audit()
    (HERE/"proof.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(proof)

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203
