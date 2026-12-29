"""Small non-V8 group through plan, emit and the same C cursor."""
from dataclasses import replace
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from codesign.tick_e2e import joint_guest as jg, joint_residency as jr
from codesign.tick_e2e.joint_exchange import Exchange
from joint_v8 import grant,ticks,workload
from fill_v8 import verify


def probe(include,out):
    packets=[]
    owners=[]
    windows=[(1024,2048)]
    addr=4096
    for i,sectors in enumerate((1,2,1)):
        size=sectors*512
        band=jr.Band(f"next{i}","diagnostic",0,1,"block",i,1024*i,20+i*2,
                     sectors,size,size-16)
        packets.append(jr.Request(band.id,band,"route",(f"use{i}",),ticks(20),ticks(6),ticks(1)))
        old=replace(band,id=f"old{i}",expert=0,lba=40+i*2,file_offset=4096+i*1024)
        owners.append(jr.Resident("cart",old,addr,f"lease{i}","all.ready"))
        windows.append((addr,addr+size))
        addr+=size
    known=frozenset(r.id for r in packets[1:])
    w=jg.Wave(workload("group",packets,{r.consumers[0]:ticks(7) for r in packets},{}),
              tuple(packets),{"cart":grant(windows),"rdram":grant([(16384,17408)])},
              tuple(owners),jr.Policy(mode="fixed",keep=tuple(("cart",b.band.id) for b in owners)),
              known,{r.id:ticks(2) for r in packets})
    x=Exchange((tuple(b.band.id for b in owners),),(0,),1,1,500,known)
    # Without the lock, an intentionally expensive replacement loses.
    assert jg.plan(w,exchange=x,refine=False)[2]["chosen"]==-1
    code='#include "joint_guest_consumer.h"\n'
    times=[]
    for n in range(3):
        active=frozenset(r.id for r in packets[1:n+1])
        fixed=replace(x,locked_slot=0,fill_eligible=active)
        p,serial,a=jg.plan(w,exchange=fixed,refine=False)
        assert a["chosen"]==0 and p.next_carry==serial.next_carry
        selected=a["selected_wave"]
        verify(selected,p,active)
        times.append(p.result.makespan)
        rows=jg.emit(selected,p)
        assert [row[1] for row in rows[:3]]==["EVICT"]*3
        code+=jg.array("variant"+str(n),rows)
    assert times[0]>times[1]>times[2]
    for change in (dict(protected=frozenset({0})),dict(locked_slot=1),
                   dict(fill_eligible=frozenset({"unadmitted"}))):
        try:
            jg.plan(w,exchange=replace(fixed,**change),refine=False)
        except ValueError:
            continue
        raise AssertionError("unsafe admission")
    code+=r"""
#include <assert.h>
struct trace {unsigned evicted,posted,uses,kept;};
static int step(void *ctx,const struct jg_action *a) {
    struct trace *t=ctx;
    if(a->opcode==JG_EVICT) ++t->evicted;
    if(a->opcode==JG_SD_ISSUE) {
        assert(t->evicted==3 && a->cart==a->request+1);
        if(a->request>t->uses) ++t->posted;
    }
    if(a->opcode==JG_USE) assert(a->request==t->uses++);
    if(a->opcode==JG_KEEP) {assert(t->uses==3);++t->kept;}
    return 0;
}
int main(void) {
    const struct jg_action *program[]={variant0,variant1,variant2};
    for(unsigned i=0;i<3;i++) {
        struct jg_cursor s;
        struct jg_cart c[4]={0};
        for(unsigned j=1;j<4;j++)
            c[j]=(struct jg_cart){.request=JG_NONE,.state=JG_READY,.retained=true};
        struct jg_ram r[1];
        struct trace t={0};
        jg_init(&s,3,c,4,r,1);
        assert(jg_run(&s,program[i],24,step,&t)==JG_DONE);
        assert(t.posted==i && t.kept==3);
    }
}
"""
    with TemporaryDirectory(dir=out) as td:
        exe=Path(td)/"probe"
        subprocess.run(["cc","-std=c11","-Wall","-Werror","-Wextra","-I"+str(include),
                       "-x","c","-","-o",str(exe)],input=code,text=True,check=True,
                       env={**os.environ,"TMPDIR":str(Path(td).resolve())})
        subprocess.run([exe],check=True)
    print("512/1024/512 bytes, 0/1/2 early posts, ticks",times)


if __name__=="__main__":
    probe(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
