"""Validate the fixed-address 636/666/722 decision after V6AD on both A12 clocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

from .activation import ISOLATED
from .activation_score import check_trace
from .ledger import check, ticks, run_layer
from .prep import e, prefetch
from .staged import match, NEW

DONORS = ("resident1","resident6")
SHAPE = "probe4only611"
CUTS = {636:NEW,666:"finish12",722:"finish13"}


def admission(root):
    folder=root/"consumer/expert/native/signed/value/a12"
    prior=json.loads((folder/"retain/admission.json").read_text())
    inputs=json.loads((folder/"taper888/prices-trace.json").read_text())["results"]
    states=[e.initial(e.allocation(prior["arena"]),
                      prior["results"][e.ARM.format(d)]["turns"]["b01"]) for d in DONORS]
    check(states[0]==states[1],"different resident addresses")
    for left,right in zip(*(inputs[e.ARM.format(d)] for d in DONORS),strict=True):
        check(all(left[k]==right[k] for k in
                  ("keys","early_jobs","first_early","first_demand","prefix_owners")),
              "different original packed geometry")


def scheduled(engine,source,i,release):
    keys,jobs=source["keys"],source["early_jobs"]
    cursor=source["first_early"]
    owners=tuple(map(tuple,source["prefix_owners"]))
    depths=tuple(map(len,owners))
    phase=e.p.splits(depths)[(cursor+len(jobs))%64]
    down=e.DOWNS[i]
    t,u,v,info=engine(down,depths,phase,0,(0,)*4,owners,0,0)
    native=e.broad.native_trace((t,u,v),info,down,e.SOURCES[i],keys,depths,cursor,jobs,owners,
                                release=release)
    return json.loads(json.dumps(native))


def cases(root):
    admission(root)
    directory=root/"early/folded/slots/prep/carry/activation"
    with gzip.open(directory/"isolated/a12.json.gz","rt") as stream:
        archive=json.load(stream)["policies"]
    controls=[(a,prefetch.prefetch(a,row,t))
              for p,i,a,row,t in prefetch.inputs(root,slots=True) if p==NEW]
    setup=dict(stream_panel=json.loads((root/"banks/active/score.json").read_text()),
               activation_panel=json.loads((directory/"score.json").read_text()),
               signed_panel=json.loads((root.parents[4]/"v6-weight-c128-20261227/reader/packet/active/score.json").read_text()))
    clock=dict(donors=e.p.STATE["donors"],range_ledger=e.p.STATE["range_ledger"],
               active=setup["stream_panel"]["clocks"],signed=setup["signed_panel"]["clocks"])
    registry={}
    for donor in DONORS:
        for tag in ISOLATED:
            key=e.KEY.format(donor)
            decoded=archive[tag][donor]["decoded"]
            check(decoded["hint_policy"]==tag,"unexpected policy")
            tr=e.joined.trace_export.export(decoded,key)
            tr.update(arm=key+"/"+tag,policy=tag)
            prep,_=e.prep_plan(setup,tag)
            engines={r:e.new_engine(clock,donor,True,r,prep)
                     for r in ("taper888-fused",*CUTS.values())}
            for i,((src,prior),row) in enumerate(zip(controls,tr["layers"],strict=True)):
                published,=[x for x in tr["spans"] if x[3]==f"L{i} list publication"]
                origin=ticks(int(row["expert"]-published[0]))
                for end in CUTS if tag==SHAPE else (636,):
                    release=CUTS[end] if i else "taper888-fused"
                    native=scheduled(engines[release],src,i,release)
                    arm=dict(tr,policy=CUTS[end])
                    lay=prefetch.prefetch(native,row,arm,fallback_period=prior.period)
                    if end==636:
                        base=lay
                        reference=native
                        gates=check_trace(native,lay,origin,tr,tag,donor)
                        check(lay.fragments==prior.fragments and lay.cursor==prior.cursor and
                              [x[:3] for x in lay.descriptors]==[x[:3] for x in prior.descriptors],
                              "different byte map or owner order")
                    else:
                        match(base,lay,end)
                        checks=lambda n:[x for x in n["events"] if x["kind"]=="read_gate"]
                        check(lay.reference==base.reference and checks(native)==checks(reference),
                              "different host calendar after recut")
                    label=(f"prep_{tag}" if donor==DONORS[0] and end==636
                           else f"cut_{donor}_{tag}_{end}")
                    name=registry.setdefault((i,lay.render()),label)
                    if end==636 and tag in ("probe4only611","probe6only611"):
                        check(name!=label,"isolated schedule has non-composable layer")
                    yield donor,tag,end,i,name,lay,native,origin,gates


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("build",type=Path)
    args=parser.parse_args()
    jobs={}
    for _,_,_,i,name,lay,*_ in cases(args.root.resolve()):
        if name.startswith("cut_"):
            jobs[name,i]=(args.build.resolve(),name,lay,"off")
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok=list(pool.map(lambda a: run_layer(*a),jobs.values()))
    check(all(ok),"invalid endpoint replay")


if __name__=="__main__":
    cli()
