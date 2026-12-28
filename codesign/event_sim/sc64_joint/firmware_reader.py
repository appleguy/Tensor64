"""Bind the integrated host reader trace to the Image C claim/confirm/PI pins.

The trace orders transfers. It has no measured CPU clock. Preserve all
addresses and requests, including warm hits into sub-page cart offsets.
The optional lookahead moves only the next SD descriptor, never a PI,
a confirmation or any RDRAM release.
"""
import argparse
import json
from pathlib import Path

from benchmarks.n64.tinybrain_answer_integrated import reader_trace
from ..v8_sd_profile import observations
from .firmware_pair import lead, ticks
from .ledger import check


GUEST=Path(reader_trace.__file__).parent
OPS=("sd_issue","sd_confirmed","pi_issue")
PAGE=131072


def source(run,req,index):
    events=index[req]
    cb=events["callback_begin"]
    origin=events["source"]
    addr=origin["cart_addr"]
    lba,n=cb["file_sector"],cb["sectors"]
    check(0<=lba and 2<=n<=256 and addr%512==0 and 0x10000000<=addr and
          addr+n*512<=0x13fe0000 and addr%PAGE+n*512<=PAGE,"invalid reader geometry")
    return run,req,lba,n,addr


def disjoint(a,b):
    return a[4]+a[3]*512<=b[4] or b[4]+b[3]*512<=a[4]


def adjacent(previous,following,blocks):
    a,b=previous,following
    if a[0]!=b[0] or a[1]+1!=b[1] or a[2]+a[3]!=b[2] or not disjoint(a,b):
        return False
    first,second=blocks.get(a[1]),blocks.get(b[1])
    return bool(first and second and first["band_id"]+1==second["band_id"]
                and first["matrix_file_byte"]==second["matrix_file_byte"]
                and first["matrix_type"]==second["matrix_type"]
                and first["first_row"]+first["rows"]==second["first_row"])


def advance(plan,blocks):
    # Adjacent in transport order. The caller still has to compute the
    # following span and its slot one band earlier than the current guest.
    out=[]
    moved=[]
    for row in plan:
        if row[0]==0 and out and out[-1][0]==2 and adjacent(out[-1][1:],row[1:],blocks):
            prev=out.pop()
            out.extend([row,prev])
            moved.append(row[2])
        else:
            out.append(row)
    return out,moved


def bind(plan,memory,clocks,order):
    active=None
    seen=set()
    rows=[]
    for op,run,req,lba,n,addr in plan:
        item=(run,req,lba,n,addr)
        offset=addr//512
        delay=0
        if op==0:
            check(active is None and req not in seen,"live SD lease")
            active=item
        elif op==1:
            check(active==item,"unexpected SD confirmation")
            for sector in range(n):
                memory[offset+sector]=lba+sector
            active=None
        else:
            check(op==2 and req not in seen,"duplicate PI")
            check(all(memory.get(offset+s)==lba+s for s in range(n)),"unfilled PI source")
            if active:
                check(disjoint(active,item) and req!=active[1],"active write overlaps PI")
                delay=ticks(lead(clocks,n,order))
            seen.add(req)
        rows.append((op,*item,delay))
    check(active is None,"unconfirmed SD")
    return rows


def schedule(trace,clocks,ahead,order):
    reader_trace.verify(trace,GUEST/"reader_callbacks.json")
    plan=[]
    summary={}
    memory={}
    for run,name in enumerate(reader_trace.RUNS):
        events=trace["runs"][name]["events"]
        by_id=reader_trace.check_order(events)
        bands={e["band_id"]:e for e in events if e["event"]=="band_begin"}
        blocks={req:bands.get(row["callback_begin"]["band_id"]) for req,row in by_id.items()}
        observed=[(OPS.index(e["event"]),*source(run,e["request_id"],by_id))
                  for e in events if e["event"] in OPS]
        ops,moved=advance(observed,blocks) if ahead else (observed,[])
        for j in range(len(OPS)):
            check([x for x in observed if x[0]==j]==[x for x in ops if x[0]==j],
                  "changed command or address order")
        rows=bind(ops,memory,clocks,order)
        opaque=[r["callback_begin"] for r in by_id.values() if r["source"]["kind"]=="native"]
        summary[name]=dict(callbacks=len(by_id),opaque=len(opaque),
                           opaque_B=sum(c["sectors"]*512 for c in opaque),
                           moved=moved,first_seq=len(plan),ops=len(rows),
                           checkpoints=sum(e["event"]=="checkpoint" for e in events))
        plan.extend(rows)
    return plan,summary


def load(trace,physical,ahead,order):
    return schedule(json.loads(trace.read_text()),observations(json.loads(physical.read_text())),
                    ahead,order)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("physical",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--ahead",action="store_true")
    p.add_argument("--order",type=int,choices=(0,1),default=0)
    a=p.parse_args()
    schedule_rows,runs=load(a.trace,a.physical,a.ahead,a.order)
    with a.out.open("x") as f:
        print(len(schedule_rows),file=f)
        for op in schedule_rows:
            print(*op,file=f)
    print(len(schedule_rows),"operations",sum(bool(r[-1]) for r in schedule_rows),"pending pairs")
