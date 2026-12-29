"""Exercise changed grants through Tick, then execute both waves in common C."""
from pathlib import Path
from dataclasses import replace
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from codesign.event_sim import v8_resident_wave as v8
from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e.joint_guest import Wave, plan, emit, array
from codesign.tick_e2e.workload import ModelWorkload
from codesign.tick_e2e.joint_placement import Pool, solve, verify, bind_prefix
from joint_v8 import ticks,grant


def exercise(full):
    win = [dict(id="a",start=0x1000,end=0x1250)]
    if full:
        win.append(dict(id="b",start=0x1400,end=0x1650))
    pools = (Pool("projection",512,64,16,16,(7,3)),)
    control = ((1,),{"projections0":0x1040})
    q,addr,audit = solve(pools,control,win,())
    assert q==(1+full,) and audit["selected"]==7+3*full
    if full:
        _,_,limited = solve(pools,control,win,(),states=1)
        assert limited["status"]=="bounded" and limited["selected"]==7
        for bad,ex in ((dict(addr,projections1=addr["projections0"]),()),
                       (addr,[(0x1030,0x1031)])):
            try:
                verify(pools,q,win,ex,bad)
            except ValueError:
                continue
            raise AssertionError("invalid guarded layout")
        cheaper = (replace(pools[0],values=(7,-2)),)
        assert solve(cheaper,control,win,())[0]==(1,)

    records = v8.bind_expert_bands({5<<20:(1,448,512,128,32,1),
                                   (5<<20)|32:(2,224,512,128,16,1)},
        image="diagnostic",sector_lba=lambda s,n:s+4096,
        geometry=(v8.ProjectionGeometry(5,"gate",48,128,32),))[0,0]
    policy,payloads = bind_prefix(pools,q,addr,{f"projections{i}":(r.band,)
                                              for i,r in enumerate(records)})
    grants = {"cart":grant((*payloads,(0x2000,0x2200))),"rdram":grant(((0x8000,0x8200),))}
    streams = []
    def planner(graph,prices,requests,grants,**kw):
        w = Wave(ModelWorkload(graph,prices,kw["decision"],{}),tuple(requests),grants,
                 kw["carry"],policy,frozenset([requests[1].id]),{r.id:ticks(1) for r in requests},
                 kw["entry"],kw["boundary"],kw["known"])
        p,_,_ = plan(w,refine=False)
        streams.append(emit(w,p))
        return p

    carry = ()
    for name,sd in (("prefill",2),("decode",1-full)):
        p,_ = v8.solve_wave(records,{3:(0,)},decision=name,layer=0,grants=grants,carry=carry,
                            policy=policy,price=lambda *_:ticks(5),planner=planner)
        assert p.traffic.sd_calls==sd and p.traffic.pi_bytes==1024 and p.traffic.valid_bytes==672
        carry = p.next_carry
    print(q,addr,audit)
    return array("prefill",streams[0])+array("decode",streams[1])


C = """
#include <assert.h>
static int step(void *ctx,const struct jg_action *a) {
    unsigned *n=ctx;
    n[a->opcode]++;
    return JG_DONE;
}
#define RUN(a) jg_run(&cursor,a,sizeof(a)/sizeof(a[0]),step,n)
int main(void) {
    struct jg_cursor cursor;
    struct jg_cart cart[3]={{0}};
    struct jg_ram ram;
    unsigned n[9]={0};
    jg_init(&cursor,2,cart,SLOTS+1,&ram,1);
    assert(RUN(prefill)==JG_DONE && n[JG_KEEP]==SLOTS && n[JG_SD_ISSUE]==2);
    for (int i=0;i<SLOTS;i++) assert(cart[i].retained && cart[i].request==i);
    jg_init(&cursor,2,cart,SLOTS+1,&ram,1);
    assert(RUN(decode)==JG_DONE && n[JG_SD_ISSUE]==4-SLOTS);
    assert(n[JG_PI_JOIN_RESTORE]==4 && n[JG_USE]==4 && n[JG_RELEASE]==4);
    return 0;
}
"""


if __name__=="__main__":
    with TemporaryDirectory(dir=sys.argv[2]) as tmp:
        for full in (0,1):
            code = '#include "joint_guest_consumer.h"\n'+exercise(full)+C
            binary = str(Path(tmp)/"consumer")
            subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-I"+sys.argv[1],
                            f"-DSLOTS={1+full}","-x","c","-","-o",binary],
                           text=True,input=code,check=True,env={**os.environ,"TMPDIR":str(Path(tmp).resolve())})
            subprocess.run([binary],check=True)

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
