"""Feed emitted rows to the unmodified guest header. Host callbacks acknowledge immediately."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import whole_split_v6 as adapter
import whole_queue_v6 as qv
import test_whole_policy as base
from codesign.tick_e2e import joint_guest
from whole_v6 import v


HARNESS = r"""
#define JG_ROLLING_SD 1
#include "joint_guest_consumer.h"
#include <assert.h>
#include <stdio.h>

struct probe { unsigned calls, fault, early; bool held; };
static int ack(void *ctx, const struct jg_action *a) {
    struct probe *p = ctx;
    ++p->calls;
    if (p->fault == a->opcode ||
        (p->fault==256u+JG_PI_JOIN_RESTORE && a->opcode==JG_PI_JOIN_RESTORE && a->request==1))
        return JG_FAULT;
    if (a->opcode == JG_PI_JOIN_RESTORE) p->held = true;
    if (a->opcode == JG_SD_ISSUE && p->held) ++p->early;
    if (a->opcode == JG_RELEASE) p->held = false;
    return JG_DONE;
}
static unsigned run(const struct jg_action *a,size_t n,unsigned count,unsigned carts,
                    unsigned rams,unsigned credit,unsigned fault) {
    struct jg_cart cart[255]={0};
    struct jg_ram ram[255];
    struct jg_cursor cursor;
    struct probe probe={.fault=fault};
    jg_init(&cursor,count,cart,carts,ram,rams);
    if (credit) assert(jg_enable_rolling_sd(&cursor,credit));
    int rc=jg_run(&cursor,a,n,ack,&probe);
    if (fault) {
        unsigned calls=probe.calls;
        assert(rc==JG_FAULT && cursor.next<n);
        assert(jg_run(&cursor,a,n,ack,&probe)==JG_FAULT && probe.calls==calls);
        if (fault==JG_PI_JOIN_RESTORE) assert(cursor.pi && ram[0].state==JG_BUSY);
        if (fault==256u+JG_PI_JOIN_RESTORE) {
            assert(cursor.used==1 && cart[0].released && cursor.pi);
            assert(ram[0].state==JG_BUSY && ram[0].request==1);
        }
        if (fault==JG_RELEASE) assert(ram[0].state==JG_USED && cursor.sd);
        for (unsigned i=0;i<carts;++i) assert(!cart[i].retained);
    } else {
        assert(rc==JG_DONE && n==probe.calls);
        if (!credit) for (unsigned i=0;i<carts;++i) assert(cart[i].retained);
    }
    return probe.early;
}
#define RUN(a,n,c,r,d,f) run(a,sizeof(a)/sizeof(*a),n,c,r,d,f)
"""


def harness(streams, reader, scratch, expected):
    parts = [HARNESS]
    tests = ["int main(void) { unsigned posts=0;"]
    unique = {}
    for rows,n,c,r,d in streams:
        key = tuple(map(tuple,rows))
        if key not in unique:
            name = f"rows_{len(unique)}"
            unique[key] = name
            parts.append(joint_guest.array(name,rows))
            if d==0 and n>1:
                for fault in ("JG_PI_JOIN_RESTORE","JG_RELEASE","256u+JG_PI_JOIN_RESTORE"):
                    tests.append(f"RUN({name},{n},{c},{r},0,{fault});")
        tests.append(f"posts+=RUN({unique[key]},{n},{c},{r},{d},0);")
    tests.append(f'assert(posts=={expected}); printf("jg_run early SD %u\\n",posts); return 0;}}')
    with TemporaryDirectory(dir=scratch,prefix="edge-test-") as folder:
        binary = Path(folder)/"edges"
        subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-I",str(reader),
                        "-x","c","-","-o",str(binary)],input="\n".join(parts+tests),text=True,
                       check=True,env=dict(os.environ,TMPDIR=str(Path(folder).resolve())))
        subprocess.run([str(binary.resolve())],check=True)


def verify(timed,old,folder,score,queue_folder,nm):
    sys.path.insert(0,str(nm.parent))
    import joint_whole_schedule as reader
    import joint_ring_v8
    import mixed_issue_v8
    import joint_precision_v8 as precision
    import joint_token_v8 as token
    root = Path(v.__file__).resolve().parent
    header = (root.parent/"tinybrain"/"v8_image_c_roll.h").read_text()
    desc = v.desc.load_description(old/"description_v8.json")
    doc = base.load(folder/"whole_split.json")
    fallback = base.load(folder/"whole_split_compound.json")
    cold = base.load(folder/"whole_cold.json")
    catalog = {g["id"]:g["requests"] for g in cold["groups"]}
    schema,work = adapter.tasks(timed,old,folder,score,8)
    assert all(doc[k]==fallback[k]==val for k,val in schema.items())
    streams,expected,volume = [],0,0
    for chunk,other,(group,i,w) in zip(doc["chunks"],fallback["chunks"],work,strict=True):
        n = len(w.requests)
        assert chunk["backend"]=="split"
        assert other==dict(chunk,backend="compound",actions=[])
        assert (group,i,n)==(chunk["id"],chunk["first"],chunk["count"])
        expected += adapter.split.check(chunk["actions"],n)
        streams.append((chunk["actions"],n,n,1,0))
        for r in catalog[group][i:i+n]:
            streams.append((r["actions"],1,1,1,0))
            volume += r["pi_bytes"]
    assert expected==sum(len(w.requests)-1 for _,_,w in work)
    rows = doc["chunks"][0]["actions"]
    for i,j in ((3,4),(6,7),(1,2),(-1,0)):
        bad = list(rows)
        bad[i],bad[j] = bad[j],bad[i]
        base.rejects(lambda:adapter.split.check(bad,len(work[0][2].requests)))
    base.rejects(lambda:adapter.split.check(rows[:-1],len(work[0][2].requests)))
    w = work[0][2]
    for enable,cost,states,seconds in ((False,0,8,.1),(True,1000000,8,.1),
                                       (True,0,1,.1),(True,0,8,0)):
        a,report = adapter.split.select(w,split_capable=enable,cart_states=states,
                                        extra_post=cost,seconds=seconds)
        if seconds==0:
            assert report["status"]=="UNKNOWN" and a
            assert report["recovered_ticks"] == report["rows"][0]["wall"]-report["rows"][1]["wall"] > 0
        else:
            assert not a and report["index"]==0
    print(len(work),"dense chunks",volume,"bytes")
    harness(streams,root,folder,expected)
    policy = base.load(queue_folder/"policy.json")
    mapping = base.SimpleNamespace(slots=[base.SimpleNamespace(allocation=s["allocation"])
                                        for s in policy["placement"]["slots"]])
    pages,_ = joint_ring_v8.check_cart(header,mapping)
    mixed = base.load(queue_folder/"decision.json")
    head = (old/"joint_actions.inc").read_text()
    attention = (old/"attention_actions.inc").read_text()
    pos = precision.load(queue_folder/"decision_plan.json",head,attention)
    token_plan = token.load(queue_folder/"decision_waves.json",desc,pos,
                            precision.action_source(head,pos.actions),attention,memory=mixed["memory"])
    mask,clocks = adapter.calibrated(timed)
    emitted = []
    for suffix,credit in (("",len(pages)),("_credit1",1)):
        compact = base.load(queue_folder/("whole_compact"+suffix+".json"))
        _,expert,start,cap = reader.load(compact,mixed,desc,pages)
        emitted.append(mixed_issue_v8.load(expert,desc,token_plan,"selected",mask))
        reader.verify_link(nm.read_text(),start,cap)
        streams = []
        for g in compact["groups"]:
            if g["mode"]=="miss":
                streams.append((g["actions"],len(g["requests"]),len(pages),len(mixed["layout"]),credit))
        harness(streams,root,folder,sum(max(n-credit,0) for _,n,_,_,_ in streams))
    assert emitted[0].expert==emitted[1].expert and emitted[0].bypass!=emitted[1].bypass
    inp = adapter.TokenInputs.deployed(timed,old)
    layers = inp.layers()
    route = inp.ranked()[0]["ids"]
    def admit(ids):
        return qv.admitted(inp,layers,token_plan.layout,clocks,0,ids,{})
    base.rejects(lambda:admit(route[:-1]))
    base.rejects(lambda:admit(route[::-1]))
    members = admit(route)
    ring = members[0][1][0].ring
    base.rejects(lambda:qv.queue.price_batch(members,first=0,depth=ring.depth+1))
    base.rejects(lambda:qv.queue.price_batch(members,first=0,depth=1,exclusions=(ring.aperture,)))
    # Byte totals are insufficient to show that the same demand was priced.
    control = qv.queue.price_batch(members[:1], first=0, depth=1)
    altered = json.loads(json.dumps(control))
    altered["windows"] = control["windows"]
    altered["calls"][0]["demand"][0]["lba"] += 1
    base.rejects(lambda:qv.queue.choose([control, altered],seconds=0))
    audit = base.load(queue_folder/"queue_prices.json")
    for layer in audit["layers"]:
        assert layer["rows"][layer["index"]]["wall"]==min(r["wall"] for r in layer["rows"])
    base.rejects(lambda:qv.queue.price_batch([],first=0,depth=1))
    print("PASS queue bindings, split, compound, changed service, timeout, denials and custody")


if __name__=="__main__":
    verify(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
