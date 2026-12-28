"""Bind the A12 b01 posted and eager expert-preparation calendars at the real HEAD boundary."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json

from .. import v6_early_slates as e
from .ledger import check, run_layer, ticks
from . import prefetch
from .staged import NEW

POLICIES = ("posted611","eager611")


def native_cases(root,policies=POLICIES):
    def read(p):
        return json.loads(p.read_text())
    setup = dict(stream_panel=read(root/"banks/active/score.json"),
                 signed_panel=read(root.parents[3].parent/"v6-weight-c128-20261227/reader/packet/active/score.json"))
    baseline = [(src,prefetch.prefetch(src,row,trace))
                for tag,_,src,row,trace in prefetch.inputs(root,slots=True) if tag==NEW]
    clock = dict(active=setup["stream_panel"]["clocks"],signed=setup["signed_panel"]["clocks"],
                 donors=e.p.STATE["donors"],range_ledger=e.p.STATE["range_ledger"])
    folder = root/"early/folded/slots/prep"
    if set(policies).intersection(e.HOT_CASES):
        setup["activation_panel"] = read(folder/"carry/activation/score.json")
    for policy in policies:
        # V6AD changes the demand clock only. Reuse posted611 through the
        # first demand post and regenerate the complete expert calendar.
        reader = "posted611" if policy in e.HOT_CASES else policy
        trace = read(folder/"paired"/f"trace-a12-{reader}.json")
        check((trace["policy"],trace["arm"],trace["id"],trace["step"],trace["hz"]) ==
              (reader,e.KEY.format("resident1")+"/"+reader,"b01",1,46875000)
              and e.release_for(policy)==e.release_for(reader),
              "wrong prep source")
        plan,early_act = e.prep_plan(setup,policy)
        engines={r:e.new_engine(clock,"resident1",True,r,plan) for r in ("taper888-fused",NEW)}
        for i,((orig,control),row) in enumerate(zip(baseline,trace["layers"],strict=True)):
            release = NEW if i else "taper888-fused"
            keys, jobs = orig["keys"],orig["early_jobs"]
            cursor = orig["first_early"]
            owners = tuple(map(tuple,orig["prefix_owners"]))
            depths = tuple(map(len,owners))
            phase = e.p.splits(depths)[(cursor+len(jobs))%64]
            down=e.DOWNS[i]
            elapsed,terms,last,info=engines[release](down,depths,phase,0,(0,)*4,owners,0,0)
            native = e.broad.native_trace((elapsed,terms,last),info,down,e.SOURCES[i],keys,
                                           depths,cursor,jobs,owners,release=release)
            native=json.loads(json.dumps(native))
            check(row["layer"]==i and cursor==row["first_early"] and
                  (reader!=policy or native["count"]==row["expert_end"]-row["expert"]),
                  "different expert wall")
            layer=prefetch.prefetch(native,row,trace,fallback_period=control.period)
            check(layer.cursor==control.cursor and layer.descriptors==control.descriptors
                  and layer.fragments==control.fragments, "changed address or PI order")
            published,=[x for x in trace["spans"] if x[3]==f"L{i} list publication"]
            origin=ticks(int(row["expert"]-published[0]))
            yield policy, i, layer, native, origin, trace, row, early_act


def inputs(root):
    for policy,i,layer,native,origin,trace,row,early_act in native_cases(root):
        spans=[x for x in trace["spans"] if x[2]==["prep"] and x[3].startswith(f"L{i} ")]
        if early_act:
            early = spans.pop(0)
            poll = next(x for x in trace["spans"] if x[3].startswith(f"L{i} early HEAD "))
            check(early[3] == f"L{i} normalized expert input before first HEAD poll" and
                  early[1]-early[0]==early_act and early[1]==poll[0],
                  "wrong normalized prep before HEAD")
        marks=[]
        for event,span in zip(native["prep"],spans,strict=True):
            check(span[:2]==[row["expert"]+event[k] for k in ("start","end")] and
                  span[3].startswith(f"L{i} rank {event['rank']} · "),"different prep clock")
            if event["kind"]=="down_activation":
                marks.append((event["rank"],origin+ticks(event["start"]),origin+ticks(event["end"])))
        check([m[0] for m in marks]==list(range(4)),"missing rank prep")
        yield policy, i, layer, marks


def job(build,policy,layer):
    return build,"prep_"+policy,layer,"off"


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","build"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    work=[job(args.build.resolve(),policy,layer) for policy,_,layer,_ in inputs(args.root.resolve())]
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok=list(pool.map(lambda a: run_layer(*a),work))
    check(all(ok),"prep calendar replay failed")


if __name__=="__main__":
    cli()
