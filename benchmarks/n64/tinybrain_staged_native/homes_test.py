"""Execute selected safe-point commands with the production joint cursor."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from codesign.tick_e2e.imem_paging import Window
from codesign.tick_e2e.joint_guest import array
from codesign.tick_e2e.joint_homes import Home,Page,Program,select
from homes_g3 import fixture
from homes_v8 import program
from codesign.tick_e2e.joint_programs import choose_program
from codesign.tick_e2e.joint_homes import page_actions
from itertools import product


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid grant or layout accepted")


def render(result):
    pages = {p["id"]:p for p in result["pages"]}
    lines = [array("actions",result["actions"]),
             "static const struct cmd { unsigned id,addr,n,pc,load; } command[]={"]
    for row in result["visits"]:
        p = pages[row["id"]]
        lines.append("{%d,%d,%d,%d,%d},"%(p["ordinal"]+1,p["address"],p["size"],p["pc"],row["load"]))
    return "\n".join(lines+["};"])


C = r"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
struct state { unsigned char imem[4096]; unsigned pending,loads,uses,fail; };
static int step(void *ctx,const struct jg_action *a) {
    struct state *s=ctx;
    if (a->opcode!=JG_USE) return JG_DONE;
    const struct cmd c=command[a->request];
    assert(!s->pending && c.addr>=512 && !(c.addr%8) && !(c.n%8));
    assert(c.addr+c.n<=sizeof(s->imem) && c.pc>=c.addr && c.pc<c.addr+c.n);
    if (c.load) {
        s->pending=1;
        if (s->fail==a->request+1u) return JG_FAULT;
        memset(s->imem+c.addr,c.id,c.n);
        s->pending=0;
        s->loads++;
    }
    assert(!s->pending && s->imem[c.pc]==c.id);
    for (unsigned i=0;i<c.n;i++) assert(s->imem[c.addr+i]==c.id);
    s->uses++;
    return JG_DONE;
}
#define RUN() jg_run(&cursor,actions,sizeof(actions)/sizeof(*actions),step,&s)
int main(void) {
    for (unsigned bad=0;bad<=1;bad++) {
        struct jg_cursor cursor;
        struct jg_cart cart={.catalog=true};
        struct jg_ram ram;
        struct state s={.fail=bad};
        jg_init(&cursor,4,&cart,1,&ram,1);
        if (bad) {
            assert(RUN()==JG_FAULT && s.pending && !s.uses && ram.state==JG_READY);
            assert(RUN()==JG_FAULT && !s.uses);
        } else {
            assert(RUN()==JG_DONE && s.uses==4 && s.loads==EXPECTED);
            printf("loads=%u second_program_pc=%#x uses=%u\n",s.loads,command[1].pc,s.uses);
        }
    }
}
"""


def main(include,out):
    wave = fixture()
    windows = (Window("protected",0,512,True),Window("a",512,1024))
    a,b = Page("a","image_a",512,"a",512),Page("b","image_b",768,"a",512)
    # Two declared diagnostic links. No real V8 or G3 entry point moves.
    one = Program("one",windows,(a,b),(("a",),("b",),("a",),("b",)))
    two = replace(one,name="two",windows=windows+(Window("b",1536,1024),),
                  pages=(a,replace(b,window="b",pc=1536)))
    home = Home("word",0x80003000,4,(0x80003000,0x80003010),16)
    other = Home("other",0x80005000,4,(0x80005000,),16)
    kwargs = dict(pairs=(("d","word","other",True),))
    # The first request is cheaper on A in isolation. Using B for the
    # first two calls avoids an extra upload, then a large advantage wins A.
    costs = ((100, 115), (612, 100), (100, 612), (100, 115))
    choices = [[((p,), n) for p,n in zip(("a","b"),row)] for row in costs]
    mixed = choose_program("mixed", windows, (a,b), choices)
    assert mixed.uses == (("b",), ("b",), ("a",), ("a",))
    def ticks(p):
        return sum(p.compute)+sum(row["ticks"] for row in page_actions(p))
    assert ticks(mixed) == min(ticks(replace(one,uses=tuple(x[0] for x in rows),
                                  compute=tuple(x[1] for x in rows))) for rows in product(*choices))
    reject(lambda:choose_program("bad",windows,(a,b),[[(("absent",),1)]]))
    reject(lambda:choose_program("bad",windows,(a,b),[[(("a",),1),(("b",),None)]]))
    reject(lambda:choose_program("bad",windows,(a,b),[[(("a",),0)]]))
    head = page_actions(program(308))
    assert [e["id"] for e in head if e["load"]] == ["head","strip"]
    assert sum(e["id"]=="head" for e in head) == 40  # initialization and 39 scans
    with TemporaryDirectory(dir=out) as td:
        for options,expected in (((one,),4),((one,two),2),((mixed,),2)):
            r,_ = select(wave,(home,other),options,**kwargs)
            assert r["homes"][0]["address"]==0x80003010
            print(r["program"],r["candidates"],flush=True)
            code = '#include "joint_guest_consumer.h"\n'+render(r)+C
            binary = str(Path(td)/"homes")
            subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-I"+include,
                            f"-DEXPECTED={expected}","-x","c","-","-o",binary],
                           input=code,text=True,check=True,env={**os.environ,"TMPDIR":str(Path(td).resolve())})
            subprocess.run([binary],check=True)
    bounded,_ = select(wave,(),(one,two),limit=1)
    assert bounded["bounded"] and bounded["program"]=="one"
    for bad in (replace(a,window="protected",pc=0),replace(a,size=1032),replace(a,pc=0),
                replace(a,size=513)):
        reject(lambda:select(wave,(),(replace(one,pages=(bad,b)),)))
    reject(lambda:select(wave,(replace(home,choices=(0x80002000,)),),(one,)))
    reject(lambda:select(wave,(replace(home,kind="code"),),(one,)))
    reject(lambda:select(wave,(replace(home,choices=(0x80003000,)),other),(one,),**kwargs))
    reject(lambda:select(wave,(replace(home,kind="code",choices=(0x80003000,)),
                                replace(other,kind="code",existing=0x80007000,choices=(0x80007000,))),
                         (one,),pairs=(("i","word","other",True),)))
    print("protected PC, alignment, DMA capacity, RAM collision, cache conflicts, bound and sticky fault passed")


if __name__=="__main__":
    main(*sys.argv[1:])

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
