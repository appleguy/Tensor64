"""Matched V8 cartridge prefix layouts and the cost of issuing across owners.

Everything is paired by (fold, native decode position). All gains are relative
to the stated control on its own clock, in ms. Never add these figures to a
saving from a different owner layout or an earlier fractional-byte replay.
"""
from argparse import ArgumentParser
from itertools import accumulate
import json
from math import ceil
from pathlib import Path
from statistics import fmean

from .v6_schedule import MS, SECTOR, PI_PAGE_BYTES
from .v6_packed_experts import FIXED, PINS, EXTENT, ORIGINAL, SLATE, LAYOUT, SCRATCH, LIMIT

NAMES=("Sky","E1","E2","E3","E4","E5","E6")
DONORS=("resident1","resident6")
CLOCK=("exposed","work","host_gap","read_cost","idle_wait","publish","gate_cost",
       "wrap","patch","cache_control","tariff")
FILES=("single-split","multi-split","single","multi","seven","inline","inline-split",
       "inline-stress","inline-edges","inline-nolines","hybrid","hybrid-split","hybrid-stress",
       "hybrid-edges","hybrid-nolines","hybrid-order","hybrid-existing","hybrid-empty")
BASE="aligned62"
DEFAULT="seven213"
TARGETS=("slots62","seven124","seven138","seven193",DEFAULT,"seven219")
CHUNKS=(1,4,8,16,32)


def deltas(base,arm):
    if len(base["rows"])!=len(arm["rows"]):
        raise ValueError("unmatched replay length")
    return [x[0]-y[0] for x,y in zip(base["rows"],arm["rows"],strict=True)]


def crossover(gains,toll=0):
    """One-time cold toll in Count. Positive prefixes can turn negative again."""
    path=[v-toll for v in accumulate(gains)]
    if not path or toll<0:
        raise ValueError("need gains and a nonnegative startup cost")
    first=next((i for i,v in enumerate(path,1) if v>0),None)
    last=max((i for i,v in enumerate(path,1) if v<=0),default=0)
    return dict(first=first,durable=last+1 if last<len(path) else None,
                total_ms=path[-1]*MS,short_ms={str(i):path[i-1]*MS for i in CHUNKS if i<=len(path)})


def comparison(cohort,base,arm,*,tolls=None):
    gain=deltas(base,arm)
    n=len(gain)
    if len(cohort)!=n or not n:
        raise ValueError("missing position")
    ledger={k:(base["terms"][k]-arm["terms"][k]) for k in CLOCK}
    if sum(ledger.values())!=sum(gain):
        raise ValueError("elapsed ledger does not close")
    blocks={}
    for (fold,step),ticks in zip(cohort,gain,strict=True):
        if not 0<=fold<len(NAMES):
            raise ValueError("unknown prompt")
        chunk=blocks.setdefault(fold,[])
        if step!=len(chunk)+1:
            raise ValueError("wrong decode ordinal")
        chunk.append(ticks)
    folds=[]
    for i,vals in blocks.items():
        trial=crossover(vals)
        fold=dict(name=NAMES[i],steps=len(vals),first_ms=vals[0]*MS,mean_ms=fmean(vals)*MS,
                  omit_ms=(sum(gain)-sum(vals))*MS/(n-len(vals)) if len(vals)<n else None,**trial)
        if tolls:
            fold["cold"]={k:crossover(vals,v) for k,v in tolls.items()}
        folds.append(fold)
    difference=lambda k:base["terms"][k]-arm["terms"][k]
    return dict(mean_ms=fmean(gain)*MS,improved=sum(x>0 for x in gain),equal=gain.count(0),
                worst_ms=min(gain)*MS,p05_ms=sorted(gain)[ceil(.05*n)-1]*MS,
                first_ms=fmean(f["first_ms"] for f in folds),
                later_ms=(fmean(t for t,(_,step) in zip(gain,cohort) if step>1)*MS
                          if len(folds)<n else None),
                terms_ms={k:v*MS/n for k,v in ledger.items()},
                service_ms=(difference("sync_service")+difference("carried_service"))*MS/n,
                saved_sectors=(difference("early_sectors")+difference("demand_sectors"))/n,
                fewer_pi=difference("pi")/n,folds=folds,
                cold_ms={k:(sum(gain)-len(folds)*v)*MS/n for k,v in (tolls or {}).items()})


def details(arm):
    a=arm["terms"]
    n=len(arm["rows"])
    if (sum(x[0] for x in arm["rows"])!=sum(a[k] for k in CLOCK)
            or a["pi_bytes"]+a["resident_bytes"]!=n*66960*SECTOR
            or a["pi_bytes"]!=a["sync_bytes"]+a["carried_bytes"]
            or a["pi"]!=a["sync_requests"]+a["carried_requests"]
            or min(arm["min_router_slack"],arm["min_terminal"])<=0):
        raise ValueError("invalid clock, payload or readiness")
    return dict(elapsed_ms=sum(a[k] for k in CLOCK)*MS/n,
                sd_MB=(a["early_sectors"]+a["demand_sectors"])*SECTOR/n/1e6,
                reads=a["pi"]/n,sync_reads=a["sync_requests"]/n,
                sync_bytes=a["sync_bytes"]/n,sync_ms=a["sync_service"]*MS/n,
                carried_ms=a["carried_service"]*MS/n,extra_issues=a["reentries"]/n,
                reissues=a["crossing"]/n,controller_debit_ms=a["page_debit"]*MS/n,
                admissions=arm["admissions"],rdram=arm["rdram"],
                min_router_slack=arm["min_router_slack"],min_terminal=arm["min_terminal"])


def layout(arm):
    addresses=arm["slots"]
    moved=sum(x!=y for x,y in zip(addresses[:FIXED],PINS[:FIXED],strict=True))
    width=arm["width"]*SECTOR
    pieces={}
    for x in addresses:
        left=PI_PAGE_BYTES-x%PI_PAGE_BYTES
        if left<width:
            key=str(left)
            pieces[key]=pieces.get(key,0)+1
    return dict(eligible=arm["cap"],bytes_each=width,moved=moved,
                addresses=addresses,seam_by_first_fragment_bytes=pieces)


def read(path):
    return json.loads(path.read_bytes())


def score(directory):
    files={f:read(directory/(f+".json")) for f in FILES}
    tape=files["inline"]
    cohort=tape["cohort"]
    if (len(cohort)!=508 or {k for k,s in cohort}!=set(range(7))
            or any(tape["prompts"][k]+step+1>128 for k,step in cohort)):
        raise ValueError("expected capped native V8 matched histories")
    for name,f in files.items():
        if (f["cohort"],f["prompts"],f["fields"])!=(cohort,tape["prompts"],tape["fields"]):
            raise ValueError(f"different cohort in {name}")
        for arm in f["results"].values():
            if len(arm["rows"])!=len(cohort):
                raise ValueError("missing observations")
            details(arm)

    # Read the measured-geometry fixture externally. No pixel/CPU duty
    # from the synthetic guest replaces the model's donor timings.
    spans=read(directory/"crossing/physical/score.json")["shapes"]
    checked={(int(n),int(left)) for n,left in (key.split("/") for key in spans)}
    plan=layout(tape["arms"]["seven219"])
    chosen=layout(files["hybrid"]["arms"][DEFAULT])
    if (chosen["moved"] or len(chosen["addresses"])!=282
            or chosen["seam_by_first_fragment_bytes"]!={"20480":20,"40960":20}):
        raise ValueError("the original starts or tested seams changed")
    if (plan["moved"]!=12 or len(plan["addresses"])!=288
            or plan["seam_by_first_fragment_bytes"]!={"20480":26,"40960":26}):
        raise ValueError("unexpected seven-in-three map")
    for size in plan["seam_by_first_fragment_bytes"]:
        if (27648,int(size)%27648) not in checked:
            raise ValueError("prefix crosses at an unmeasured offset")

    old=read(directory.parent/"tight-pins/price.json")["prices"]
    results={}
    metrics={}
    for donor in DONORS:
        def get(file,arm,suffix):
            return files[file]["results"][f"{donor}/{arm}/0/exposure8/1/long"+suffix]
        def primary(arm):
            return get("hybrid" if arm==DEFAULT else "inline",arm,"/center/inline0")
        ref=primary(BASE)
        small=primary("seven193")
        full=primary("seven219")
        best=primary(DEFAULT)
        for k in (BASE,"seven193","seven219"):
            if primary(k)!=get("hybrid",k,"/center/inline0"):
                raise ValueError(f"control changed in 213-slot comparison for {k}")
        if (primary("slots62")["rows"]!=primary("bands62")["rows"]
                or primary("seven_linear219")["rows"]!=full["rows"]):
            raise ValueError("scratch schedule changed a matched row")
        if any(primary(name)["terms"]["reentries"] for name in TARGETS):
            raise ValueError("whole-band plan required unmodeled owner splits")
        control={}
        for name,file,suffix in (("explicit","single-split",""),("explicit_grouped","multi-split","/-1/0"),
                                 ("one","single","/center"),("outer","multi","/center/0"),
                                 ("outer284","multi","/center/284"),("inner","inline","/center/inline0"),
                                 ("inner284","inline","/center/inline284"),
                                 ("explicit_inline","inline-split","/-1/inline0")):
            old_arm=get(file,BASE,suffix)
            new_arm=get(file,"slots62",suffix)
            dense=get(file,"bands62",suffix)
            control[name]=dict(aligned=details(old_arm),slots=details(new_arm),
                               same_space_ms=fmean(deltas(old_arm,new_arm))*MS,
                               shuffle_ms=fmean(deltas(dense,new_arm))*MS,
                               saved_service_ms=sum(old_arm["terms"][k]-new_arm["terms"][k]
                                              for k in ("sync_service","carried_service"))*MS/len(cohort))
        variants={}
        for group in ("hybrid-stress","hybrid-edges","hybrid-split","hybrid-nolines","hybrid-order"):
            for key,base in files[group]["results"].items():
                if not key.startswith(f"{donor}/{BASE}/"):
                    continue
                rows=files[group]["results"]
                label=group+"/"+key.split("/",2)[2]
                costs={}
                for arm in TARGETS:
                    tag=key.replace(BASE,arm)
                    old_rows=files.get(group.replace("hybrid","inline"),{}).get("results",{})
                    if tag in old_rows and (old_rows[key]!=base or
                            tag in rows and rows[tag]!=old_rows[tag]):
                        raise ValueError("sensitivity failed to reproduce the earlier control")
                    if tag in rows or tag in old_rows:
                        costs[arm]=fmean(deltas(base,rows[tag] if tag in rows else old_rows[tag]))*MS
                variants[label]=dict(saved_ms=costs,min_router_slack=base["min_router_slack"],
                                     last26_ms=costs["seven219"]-costs["seven193"],
                                     last6_ms=costs["seven219"]-costs[DEFAULT])
        # Matched cold starts have the original 69 pins from the outset.
        # Also test a conversion from an existing 193-extension installation.
        # First use raw 12x108 sectors at 23.027 MB/s. A larger 16x136 job
        # batch from the earlier study provides a separate high-cost example.
        charges=old[donor+"/compact"]["16"]["cold_fills"]
        if len({x["count"] for x in charges})!=1 or any(x["sectors"]!=2176 for x in charges):
            raise ValueError("cold batch assumption changed")
        tolls=dict(reload_payload=ceil(plan["moved"]*plan["bytes_each"]/(23027*MS)),
                   larger_batch=charges[0]["count"])
        summary={k:comparison(cohort,ref,primary(k)) for k in TARGETS}
        by_cap={k:details(primary(k)) for k in (BASE,*TARGETS)}
        extra=comparison(cohort,small,full,tolls=tolls)
        conversion=comparison(cohort,best,full,tolls=tolls)
        starts={}
        for boot in ("existing","empty"):
            f="hybrid-"+boot
            deferred=files[f]["deferred"]
            if files[f]["boot"]!=boot:
                raise ValueError("incorrect boot comparison")
            for k,indices in deferred.items():
                expected=list(range(FIXED)) if boot=="empty" else [
                    j for j,x in enumerate(files[f]["arms"][k]["slots"][:FIXED]) if x!=PINS[j]]
                if indices!=expected:
                    raise ValueError("invalidated the wrong installed prefixes")
            a,b,c,d=[get(f,k,"/center/inline0") for k in (BASE,"seven193",DEFAULT,"seven219")]
            if boot=="existing" and (a,b,c)!=(ref,small,best):
                raise ValueError("unchanged owners should be retained")
            starts[boot]=dict(primary=comparison(cohort,a,c),
                             extra20=comparison(cohort,b,c),last6=comparison(cohort,c,d),
                             initial_valid={k:FIXED-len(v) for k,v in deferred.items()},
                             observations={k:details(get(f,k,"/center/inline0")) for k in deferred})
        results[donor]=dict(primary=summary,observations=by_cap,controls=control,
                            versus_no_extension=comparison(cohort,primary("aligned0"),best),
                            variants=variants,last26=extra,extra20=comparison(cohort,small,best),
                            last6=conversion,starts=starts,tolls_count=tolls,
                            extra_allowance_ms_per_prompt=conversion["mean_ms"]*len(cohort)/7)
        for k,c in summary.items():
            metrics[f"{donor}_{k}_ms"]=c["mean_ms"]
        metrics.update({donor+"_last26_ms":extra["mean_ms"],
                        donor+"_last26_if_reload_ms":extra["cold_ms"]["reload_payload"],
                        donor+"_single_carry_ms":control["one"]["same_space_ms"],
                        donor+"_outer_check_ms":control["outer"]["same_space_ms"],
                        donor+"_explicit_shuffle_ms":control["explicit"]["shuffle_ms"],
                        donor+"_whole_steps_faster":summary[DEFAULT]["improved"],
                        donor+"_213_vs_193_ms":results[donor]["extra20"]["mean_ms"],
                        donor+"_219_vs_213_ms":conversion["mean_ms"],
                        donor+"_219_if_moved_cold_ms":starts["existing"]["last6"]["mean_ms"],
                        donor+"_213_empty_ms":starts["empty"]["primary"]["mean_ms"],
                        donor+"_min_early_count":by_cap[DEFAULT]["min_router_slack"]})
    return dict(donors=results,positions=len(cohort),prompts=tape["prompts"],
                recommended=DEFAULT,plans={k:(chosen if k==DEFAULT else layout(tape["arms"][k]))
                                           for k in (BASE,*TARGETS)},
                memory=dict(attention=LAYOUT,extension=EXTENT,original=ORIGINAL,
                            scratch=[SCRATCH,LIMIT],early=SLATE),
                limits="Differences within equal clocks. 69 initially valid except where specified. Fixed CPU math. "
                       "Timing transfers do not establish physical packed kernel performance."),metrics


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    folder=parser.parse_args().directory
    result,metrics=score(folder)
    for name,data in (("score.json",result),("tracking-metrics.json",metrics)):
        (folder/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics))


if __name__=="__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.37
