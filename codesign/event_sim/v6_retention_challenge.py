"""Paired folded V6 retention challenge using naturally redirected prefill jobs."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import importlib.util
from io import BytesIO
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys

from . import v6_early_slates as early, v6_resource_run as resource
from .v6_schedule import SECTOR, MS

CASES = ("one-home", "compact")
FORECAST_COST = 53715
EXTRA_DECODE_PROBE = 16  # one existing admission-test proxy per eligible layer


def arena_for(arena, mode):
    """Preserve cart reservations and choose from the original trained fixed order."""
    if mode not in CASES:
        raise ValueError(mode)
    lower, old_end = arena["gap"]
    upper = arena["available_for_expansion"][1] - arena["prospective_qko_extra"]
    if not lower < old_end <= upper <= arena["program"][0]:
        raise ValueError("retention aperture collides with program or expansion")
    homes = [dict(h) for h in arena["gap_slots"]]
    old_keys = {(h["layer"], h["key"]) for h in homes}
    cursor = lower if mode == "compact" else old_end
    if mode == "compact":
        for home in homes:
            home["start"] = cursor
            cursor += home["sectors"] * SECTOR
    additions = []
    for layer, key, _ in arena["fixed_starts"]:
        if (layer, key) in old_keys:
            continue
        total = early.p.v6c.offsets(early.DOWNS[layer])[-1] // SECTOR
        for jobs in (3, 2):
            sectors = total - (6-jobs)*256
            if cursor + sectors*SECTOR <= upper:
                depth = max(i for i, n in enumerate(early.WARM) if n <= sectors)
                additions.append(dict(layer=layer,key=key,start=cursor,sectors=sectors,
                                      jobs=jobs,depth=depth))
                cursor += sectors*SECTOR
                break
    homes.extend(additions)
    end = lower
    for home in sorted(homes,key=lambda h:h["start"]):
        if home["start"] < end or home["start"] % SECTOR:
            raise ValueError("overlapping or unaligned retained home")
        end = home["start"] + home["sectors"]*SECTOR
    if end != cursor or not additions:
        raise ValueError("no usable retained extension")
    return dict(arena,gap=[lower,end],gap_slots=homes,headroom_end=upper,
                extension_homes=additions,remaining_bytes=upper-end)


def price_admission(task):
    import seed
    import worker
    donor,names=task
    data,active,prompts,arena,old=PRE
    model,_,_=worker.setup(data,donor)
    fixed,lazy,_=early.allocation(arena)
    homes={(h["layer"],h["key"]):seed.Home(h["start"],h["sectors"],h["jobs"],h["depth"])
           for h in arena["gap_slots"]}
    turns={}
    for name in names:
        _,seeds,counts=seed.prefill(model,prompts[name],active[name],data["layout"],
                                     fixed,lazy,homes,"gap_prefix")
        prior=old["results"][early.ARM.format(donor)]["turns"][name]["prefill"]
        if any(counts[f]!=prior[f] for f in ("prefill_bytes","prefill_jobs")):
            raise ValueError("changed prefill card workload")
        turns[name]=dict(prefill=dict(counts),seeded=[[i,k,h.depth] for (i,k),h in seeds.items()],
                         delta={f:counts[f]-prior.get(f,0) for f in
                                ("prefill","check","redirect","prefill_pi_delta","prefill_bytes","prefill_jobs")})
    return donor,turns


def score(old,new,turns,arena,mode):
    a,b=old["decoded"],new["decoded"]
    if a["fields"]!=b["fields"] or a["lengths"]!=b["lengths"]:
        raise ValueError("input or output histories differ")
    field=a["fields"].index("count")
    donor=next(iter(a["results"])).split("/")[1]
    key=early.KEY.format(donor)
    aa,bb=a["results"][key]["rows"],b["results"][key]["rows"]
    deltas=[]
    charge=EXTRA_DECODE_PROBE*len({h["layer"] for h in arena["extension_homes"]})
    for x,y in zip(aa,bb,strict=True):
        if x[:3]!=y[:3]:
            raise ValueError("position mismatch")
        deltas.append(y[field]-x[field]+charge)
    totals=Counter()
    for t in turns.values():
        totals.update(t["delta"])
    old_t,new_t=old["total"],new["total"]
    traffic={f:new_t[f]-old_t[f] for f in
             ("early_all","demand","admissions","early_jobs","cold_jobs","pieces","expert","prediction")}
    if traffic["prediction"]:
        raise ValueError("forecast price changed")
    return dict(mode=mode,positions=len(deltas),decode_delta_count=sum(deltas),
                decode_delta_ms=sum(deltas)*MS/len(deltas),
                win=sum(x<0 for x in deltas),lose=sum(x>0 for x in deltas),
                decode_probe_count=charge,prefill_delta_ms_per_prompt=totals["prefill"]*MS/len(turns),
                prefill=totals,sd_B_per_position=(traffic["early_all"]+traffic["demand"])*SECTOR/len(deltas),
                traffic=traffic,turns=turns)


def work(params, extra):
    import seed
    global PRE
    data,prefill,frozen=params["early"],params["prefill"],params["frozen"]
    old=data["retained"]
    prompts=seed.pf.traffic.read_prompts(prefill["tape"])
    groups=seed.pf.traffic.read_step_zero(prefill["trace"],prompts)
    scored=early.v6_trace.read_trace(data["routes"])[0][4,"free"]
    if set(prompts)!=set(scored) or any(seq[0].input_id!=prompts[name][-1]
                                       or seq[0].n_input!=len(prompts[name]) for name,seq in scored.items()):
        raise ValueError("prefill/route identity mismatch")
    active={name:seed.demand(prompts[name],groups[name],prefill["layout"]) for name in prompts}
    names=list(scored)
    results={}
    for mode in CASES:
        arena=arena_for(old["arena"],mode)
        PRE=(prefill,active,prompts,arena,old)
        tasks=[(d,names[i:i+8]) for d in early.DONORS for i in range(0,len(names),8)]
        admissions={early.ARM.format(d):dict(turns={}) for d in early.DONORS}
        with multiprocessing.get_context("fork").Pool(4) as pool:
            for donor,turns in pool.imap(price_admission,tasks):
                admissions[early.ARM.format(donor)]["turns"].update(turns)
        candidate=early.execute(dict(data,retained=dict(arena=arena,results=admissions)),
                                BytesIO(extra))
        scored_case=candidate["policies"]["aligned-fused"]
        results[mode]=dict(arena=arena,donors={d:score(frozen[d],scored_case[d],
                          admissions[early.ARM.format(d)]["turns"],arena,mode) for d in early.DONORS})
    return results


def paired(root,out,reader):
    path=root/"consumer/expert/native/signed/value/a12/replay.py"
    spec=importlib.util.spec_from_file_location("a12_replay",path)
    launch=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    v=launch.value
    data,archive=early.inputs(root,reader,FORECAST_COST,["aligned-fused"],4,False,
                              panel4=True,folded=True)
    _, prefill, _=v.inputs()
    if reader=="body":
        route=Path(data["path"])
        body=resource.inputs(root,"prefill",paired=root/"consumer/count/score.json",routes=route)
        body["tape"]=[s for s in route.with_name("body.tsv").read_text().splitlines()
                      if s.startswith("PROMPT\t")]
        prefill.update(body)
    frozen=json.loads(gzip.decompress((root/"early/folded/fuse"/f"{reader}.json.gz").read_bytes()))
    if frozen["cost"]!=data["cost"] or frozen["forecast_source"]!=data["forecast_source"]:
        raise ValueError("folded control mismatch")
    program="""from codesign.event_sim import v6_retention_challenge as lane
output = lane.work(incoming["params"], sys.stdin.buffer.read())
sys.stdout.buffer.write(gzip.compress(json.dumps(output).encode(), 4))
"""
    # The existing in-memory launcher transports only decoded baseline fields.
    try:
        raw=v.remote(program,dict(params=dict(early=data,prefill=prefill,
                     frozen=frozen["policies"]["aligned-fused"])),archive)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"X570 retention replay failed for {reader}: {error.returncode}") from None
    (out/f"{reader}.json").write_text(json.dumps(json.loads(gzip.decompress(raw)),indent=2)+"\n")


def main():
    ap=ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--reader",choices=("a12","body"),action="append")
    a=ap.parse_args()
    sys.modules[__spec__.name]=sys.modules[__name__]
    for reader in a.reader or ("a12","body"):
        paired(a.root,a.out,reader)


if __name__=="__main__":
    main()
