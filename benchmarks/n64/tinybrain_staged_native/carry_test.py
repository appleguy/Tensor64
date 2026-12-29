"""Use the unmodified ordered cursor for two consecutive admitted groups."""
from dataclasses import replace
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import sys
from carry_v8 import (catalog,load,template,services,SD_EXTRA,HERE,jg,jr,ticks)
from codesign.tick_e2e.joint_exchange import Exchange
from joint_v8 import grant,workload

TEST=r"""
#include <assert.h>
#include <stdio.h>
#define N(a) (sizeof(a)/sizeof((a)[0]))
struct counts { unsigned sd,keep,evict,use,pi; int stop; };
static int step(void *ctx,const struct jg_action *a) {
    struct counts *p=ctx;
    if(a->opcode==JG_SD_ISSUE) p->sd++;
    if(a->opcode==JG_EVICT) p->evict++;
    if(a->opcode==JG_KEEP) { assert(p->use==28); p->keep++; }
    if(a->opcode==JG_USE) { assert(p->use==a->request); p->use++; }
    if(a->opcode==JG_PI_JOIN_RESTORE && ++p->pi==28 && p->stop) return -71;
    return 0;
}
static void pair(const struct jg_action *a,size_t n,const struct jg_action *b,size_t m,
                 int replace,int fault) {
    struct jg_cart cart[85]={0};
    struct jg_ram ram[1];
    for(unsigned i=1;i<85;i++)
        cart[i]=(struct jg_cart){.request=JG_NONE,.state=JG_READY,.retained=true};
    struct jg_cursor cursor;
    struct counts p={.stop=fault};
    jg_init(&cursor,28,cart,85,ram,1);
    int rc=jg_run(&cursor,a,n,step,&p);
    if(fault) {
        assert(rc==-71 && cursor.pi && !p.keep && p.evict==28 && p.use==27);
        assert(jg_run(&cursor,a,n,step,&p)==-71 && p.pi==28);
        return;
    }
    assert(!rc && p.sd==28 && p.use==28 && p.pi==28);
    assert(p.keep==28u*replace && p.evict==p.keep);
    /* Re-admit the same group. Receipts remain bound to the same identities. */
    for(unsigned i=57;i<85;i++)
        assert(cart[i].retained && cart[i].request==(replace ? i-57 : JG_NONE));
    struct counts q={0};
    jg_init(&cursor,28,cart,85,ram,1);
    assert(!jg_run(&cursor,b,m,step,&q));
    assert(q.sd==(replace ? 0u : 28u) && q.use==28 && q.pi==28 && !q.keep && !q.evict);
    printf("KEEP=%u EVICT=%u SD=%u+%u PI=%u USE=%u\n",p.keep,p.evict,p.sd,q.sd,p.pi+q.pi,p.use+q.use);
}
int main(void) {
    pair(case_policy,N(case_policy),again_policy,N(again_policy),0,0);
    pair(case_alt,N(case_alt),again_alt,N(again_alt),1,0);
    pair(case_alt,N(case_alt),again_alt,N(again_alt),1,1);
}
"""


def run(timed,out,include):
    slots,starts=load(HERE/"placement.json")
    bands,sizes=catalog()
    w,x=template(1,bands,slots[starts[1]:starts[2]],dict(services(timed))[sizes[1]])
    cases=again=""
    for name,delay in (("policy",0),("alt",SD_EXTRA)):
        v=replace(w,requests=tuple(replace(r,sd=ticks(r.sd.value+delay)) for r in w.requests))
        p,serial,a=jg.plan(v,exchange=x,refine=False)
        rows=jg.emit(v,p)
        assert p.traffic.pi_bytes==sizes[1] and p.traffic.sd_bytes==sizes[1]
        assert a["chosen"]==(2 if delay else -1)
        cases+=jg.array("case_"+name,rows)
        policy=jr.Policy(mode="fixed",keep=tuple(("cart",r.band.id) for r in p.next_carry))
        next_wave=replace(v,policy=policy,carry=p.next_carry,model=replace(v.model,identity="again"))
        second,_,_=jg.plan(next_wave,refine=False)
        again+=jg.array("again_"+name,jg.emit(next_wave,second))
    assert cases==(out/"carry_cases.inc").read_text()
    assert jg.plan(v,exchange=replace(x,protected=frozenset({2})),refine=False)[2]["chosen"]==-1
    limited=jg.plan(v,jr.Budget(max_candidates=1),exchange=x,refine=False)[2]
    assert limited["bounded"] and limited["chosen"]==-1
    try:
        jg.plan(replace(v,carry=v.carry[:-1]),exchange=x,refine=False)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted partial incoming owner")
    # Second geometry, one 512-byte cart band in two cart windows.
    b=jr.Band("x","test",0,1,"other",0,0,1,1,512,272)
    r=jr.Request("x",b,"route",("use",),ticks(10),ticks(4),ticks(1))
    old=jr.Resident("cart",replace(b,id="y",expert=2,file_offset=512,lba=2),2048,"old","ack")
    small=jg.Wave(workload("one",[r],{"use":ticks(7)},{}),(r,),
                  {"cart":grant([(1024,1536),(2048,2560)]),"rdram":grant([(4096,4608)])},
                  (old,),jr.Policy(mode="fixed",keep=(("cart","y"),)),frozenset(),{"x":ticks(1)})
    offer=Exchange((("y",),),(0,),1,1,0)
    for fee,expected in ((0,0),(12,-1)):
        p,_,audit=jg.plan(small,exchange=replace(offer,fee=fee),refine=False)
        assert audit["chosen"]==expected
        assert ("EVICT" in [row[1] for row in jg.emit(small,p)])==(expected==0)
    with TemporaryDirectory(dir=out) as td:
        exe=Path(td)/"carry"
        subprocess.run(["cc","-O2","-std=c11","-Wall","-Wextra","-Werror","-I"+str(include),
                        "-x","c","-","-o",str(exe)],check=True,text=True,
                       input='#include "joint_guest_consumer.h"\n'+cases+again+TEST)
        subprocess.run([exe],check=True)
    print("sticky last PI failure, protected owner, bounded incumbent, incomplete ack and second geometry passed")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
