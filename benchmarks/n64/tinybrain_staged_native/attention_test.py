"""Exercise the same cursor with one or two destination leases."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
from dataclasses import replace
import attention_v8 as a
from attention_check import verify

C=r"""
#include <assert.h>
#include <stdio.h>
#include "joint_guest_consumer.h"
#include "attention_actions.inc"
struct probe { unsigned next,uses,posts,busy,fail,output; };
static int callback(void *ctx,const struct jg_action *a) {
    struct probe *p=ctx;
    switch (a->opcode) {
    case JG_PI_ISSUE:
        assert(!p->busy && a->request==p->next);
        p->busy=1;
        if (p->uses<a->request) p->posts++;
        break;
    case JG_PI_JOIN_RESTORE:
        assert(p->busy && p->next==a->request);
        if (p->fail && a->request==1) return -7;
        p->busy=0; p->next++; break;
    case JG_USE:
        assert(p->uses==a->request && p->next==a->request+1u);
        p->output=p->output*31u+(++p->uses); break;
    case JG_RELEASE: assert(p->uses==a->request+1u); break;
    default: assert(0);
    }
    return 0;
}
static unsigned run(const struct jg_action *rows,unsigned n,unsigned slots,unsigned posts,unsigned fail) {
    struct jg_cursor cursor;
    struct jg_cart cart={.catalog=true};
    struct jg_ram ram[2];
    struct probe p={.fail=fail};
    jg_init(&cursor,n,&cart,1,ram,slots);
    int rc=jg_run(&cursor,rows,4*n,callback,&p);
    if (fail) {
        assert(rc==-7 && cursor.pi && ram[1].state==JG_BUSY && p.uses==1);
        assert(jg_run(&cursor,rows,4*n,callback,&p)==-7 && p.uses==1);
    } else assert(rc==JG_DONE && !p.busy && p.uses==n && p.posts==posts);
    return p.output;
}
"""

def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("unexpected acceptance")

def test(timed,lane,include):
    matrix=a.catalog()
    phases=a.phases(timed)
    proxy=a.project_ticks(timed)
    costs=a.prices(phases[2],matrix,proxy)
    reject(lambda:a.prices(phases[1],matrix,proxy))
    ram=tuple(map(tuple,json.loads((lane/"attention_witness.json").read_text())["landings"]))
    reject(lambda:a.grant([ram[0],ram[0]]))
    code,checks=C,["int main(void) {"]
    i=0
    for m in matrix[:4]:
        n=len(m)
        role=m[0][0].role
        w=a.wave(m,costs[i:i+n],ram[:1])
        rows,control,early,_=a.pair(w)
        assert rows[0]==rows[1] and all(r[3]==0 for r in rows[1])
        verify(w,early,"serial")
        reject(lambda:a.j.emit(replace(w,carry=w.carry[1:]),early))
        code+=a.j.array("one_"+role,rows[0])
        checks.extend([f"unsigned {role}=run(one_{role},{n},1,0,0);",
                       f"assert({role}==run(jg_{role}_serial,{n},2,0,0));",
                       f"assert({role}==run(jg_{role}_early,{n},2,{n-1},0));",
                       f"run(jg_{role}_early,{n},2,0,1);"])
        i+=n
    with tempfile.TemporaryDirectory(dir=lane) as td:
        binary=str(Path(td)/"attention_test")
        subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-I"+str(lane),
                        "-I"+str(include),"-x","c","-","-o",binary],text=True,
                       input=code+"\n".join(checks+["return 0;}"]),check=True,
                       env={**os.environ,"TMPDIR":str(Path(td).resolve())})
        subprocess.run([binary],check=True)
    print("Four one-landing serial cases, eight matched streams, four retained faults passed")

if __name__=="__main__":
    test(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
