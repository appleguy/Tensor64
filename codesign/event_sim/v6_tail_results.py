"""Cost and address ledger for six optional packed expert prefix destinations.

Compare with the existing 213 additions at the same physical-issue calibration.
Use actual, fully joined byte ranges. A shared synthetic miss stress is distinct
from the extra lookup tax paid only by the candidate.
"""
from argparse import ArgumentParser
from itertools import pairwise, product
import json
from pathlib import Path

from . import v6_packed_experts as p
from .v6_packed_replay import ARMS
from .v6_packed_results import comparison, details, read, DONORS, DEFAULT, BASE
from .v6_issue_results import check_cohort
from .v6_schedule import MS, SECTOR, PI_PAGE_BYTES

FILES=("paired","misses","critical","rare","empty","edges","split","slow",
       "pocket","fallback","post","pocket_cost","stress","blank","switch",
       "transfer","frontier","combined","final","miss165","combined5","line")
LEVELS=(213,214,215,216,217,218,219)
MODES=("tail","pocket")


def addresses(mode):
    """Enumerate all real addresses including depths absent on held prompts."""
    selected=ARMS[mode+"219"].slots()
    base=ARMS[DEFAULT].slots()
    if selected[:282]!=base or len(set(selected))!=288:
        raise ValueError("original slot displaced")
    fresh=selected[282:]
    spans=sorted((a,a+108*SECTOR) for a in fresh)
    p.check_writer(mode,spans,0)
    if any(b>c for (_,b),(c,_) in pairwise(spans)):
        raise ValueError("overlapping extra destinations")
    data={}
    for q,d in product((288,420),range(5)):
        jobs=p.scratch(q,108,d,mode)
        lo=p.warm(108,mode)[d]*SECTOR
        # Count the union of actual cart addresses and reconstruct every
        # logical band even when the first owner starts mid-descriptor.
        for a,off,size in jobs:
            if (off!=lo or a%SECTOR or not 0<size<=PI_PAGE_BYTES or
                    any(a<v and a+size>u for u,v in spans)):
                raise ValueError("bad scratch length or prefix collision")
            lo+=size
        if lo!=p.offsets(q)[-1]:
            raise ValueError("expert tail lost")
        for start in fresh:
            hot=(start,*p.SLATE[:3])[:d]
            bands=p.rank_pieces(q,108,hot,False,mode)
            warm=p.warm(108,mode)
            owners=[(a,warm[i]*SECTOR,(warm[i+1]-warm[i])*SECTOR) for i,a in enumerate(hot)]
            for i,(need,pieces) in enumerate(bands):
                for a,n,to,off in pieces:
                    if not any(a-z==off-b and 0<=a-z<=length-n
                               for z,b,length in owners+list(jobs[:need])):
                        raise ValueError("read outside a fully observed owner")
                    if off!=p.offsets(q)[i]+to:
                        raise ValueError("incorrect band reconstruction")
                    if mode=="pocket" and off>=warm[d]*SECTOR and len(pieces)!=1:
                        raise ValueError("unexpected cold PI seam")
        data[f"{q}/{d}"]=[[a,off,n] for a,off,n in jobs]
    return dict(valid_slots=288,base=base,extra=fresh,slot_bytes=108*SECTOR,
                scratch=p.scratch_ranges(mode),jobs=data,job_fields=["cart","expert_offset","bytes"])


def audit(row,scope,fee,job_fee):
    a=row["terms"]
    n=len(row["rows"])
    calls=a["address_reads"]
    misses=a.get("address_misses",0)
    extra=row["admissions"].get("tail",{})
    if ((scope=="all" and misses!=calls) or
            (scope=="tail" and misses!=sum(extra["uses"].values())) or
            misses*fee!=a.get("miss_cost",0) or a["address_cost"]!=3*calls+misses*fee or
            a.get("cold_jobs",0)*job_fee!=a.get("descriptor_cost",0) or
            not 0<=misses<=calls<=n*48):
        raise ValueError("incorrect issue bill")
    if extra and len(extra["first"])!=sum(extra["loads"].values()):
        raise ValueError("wrong number of initial landings")
    return dict(lookups=calls,misses=misses,lookup_ms=a["address_cost"]*MS/n,
                descriptor_ms=a.get("descriptor_cost",0)*MS/n,
                jobs=a.get("cold_jobs"),seams=a["crossing"],**details(row))


def score(directory):
    ref=read(directory.parent/"paired.json")
    obs=read(directory.parent/"physical/score.json")
    cohort=ref["cohort"]
    held=set(map(tuple,cohort))
    cases={}
    ledger={}
    for file in FILES:
        data=read(directory/(file+".json"))
        check_cohort(data,ref)
        if data["issue"]!=obs["price"]:
            raise ValueError("different measurement")
        for key,row in data["results"].items():
            donor,arm,media,policy,frame,order,wire,inline,issue,*risk=key.split("/")
            if (len(row["rows"])!=508 or (policy,frame,order,inline,issue)!=(
                    "exposure39" if file=="line" else "exposure8","1","low","inline0","center")
                    or data["arms"][arm]["slots"]!=list(ARMS[arm].slots())):
                raise ValueError("unmatched placement or cohort")
            if data.get("boot","installed")!=("empty" if file in ("empty","blank") else "installed"):
                raise ValueError("different initial owners")
            scope,cost,job=(risk+["0"])[:3] if risk else ("none","0","0")
            index=(donor,file,arm,int(media),wire,scope,int(cost),int(job))
            if index in cases:
                raise ValueError("duplicate case")
            cases[index]=row
            ledger[index]=audit(row,scope,int(cost),int(job))
    plans={k:addresses(k) for k in MODES}
    results={}
    metrics={}
    for donor in DONORS:
        def get(arm,file="final",media=0,wire="center",scope="none",miss=0,job=0,summary=False):
            idx=(donor,file,arm,media,wire,scope,miss,job)
            return (ledger if summary else cases)[idx]
        def compare(base,candidate):
            return comparison(cohort,base,candidate)
        def gain(a,b):
            return compare(a,b)["mean_ms"]
        old=get(DEFAULT)
        aligned=get(BASE)
        for k in (BASE,DEFAULT):
            prev=ref["results"][f"{donor}/{k}/0/exposure8/1/low/center/inline0/center"]
            if get(k)["rows"]!=prev["rows"]:
                raise ValueError("prior calibrated reference changed")
        if any(get(m+"213")["rows"]!=old["rows"] for m in MODES):
            raise ValueError("213 treatment changed the reference")
        variants={}
        for mode in MODES:
            arm=mode+"219"
            alt=get(arm)
            nominal=compare(old,alt)
            first=alt["admissions"]["tail"]["first"]
            for label,(step,layer,key,minimum,head,logical) in first.items():
                fold,index=map(int,label.split("/"))
                if (not 1<=minimum<=head or head-minimum>=8 or
                        (layer*24+key)*2448!=logical or (fold,step) not in held
                        or not 0<=index<6):
                    raise ValueError("unverified page landing")
            if any(get(arm,f)["rows"]!=alt["rows"] for f in (
                    ("paired","pocket") if mode=="tail" else ("pocket",))):
                raise ValueError("repeated arm changed")
            pfile="misses" if mode=="tail" else "pocket_cost"
            blank="empty" if mode=="tail" else "blank"
            mediacase="slow" if mode=="tail" else "stress"
            scopes=("prompt","step","all") if mode=="tail" else ("prompt","all","tail")
            shared={}
            for s in scopes:
                ctrl=mode+"213"
                pair=[get(k,pfile,scope=s,miss=128) for k in (ctrl,arm)]
                shared[s]=dict(saved_ms=gain(*pair),candidate_only_ms=gain(old,pair[1]),
                               misses=[x["terms"]["address_misses"] for x in pair])
            post={v:gain(old,get(arm,"post" if v in (3,16,24,32) else "frontier",job=v))
                  for v in (3,16,20,21,24,32)}
            combined={v:gain(old,get(arm,"combined5" if v in (5,6) else "combined",
                                     scope="all",miss=128,job=v)) for v in (3,4,5,6,16)}
            crossing=compare(get("seven193","fallback",wire="-1"),
                             get(arm,"fallback",wire="-1"))
            frequent={163:gain(old,get(arm,"switch",scope="all",miss=163))}
            frequent.update({v:gain(old,get(arm,"miss165",scope="all",miss=v)) for v in (165,166,168)})
            rare={v:gain(old,get(arm,"transfer",scope="tail",miss=v)) for v in (18000,19000,20000)}
            if mode=="tail":
                frequent.update({v:gain(old,get(arm,"critical",scope="all",miss=v)) for v in (160,162,164,192)})
                rare.update({v:gain(old,get(arm,"rare",scope="tail",miss=v)) for v in (128,1024,16384,20480)})
            stress={v:gain(get(mode+"213",mediacase,media=v),get(arm,mediacase,media=v)) for v in (10,20)}
            variants[mode]=dict(primary=nominal,vs_aligned=compare(aligned,alt),ledger=get(arm,summary=True),
                empty=compare(get(mode+"213",blank),get(arm,blank)),manual_vs_193=crossing,
                no_lines=compare(get(DEFAULT,"line"),get(arm,"line")),
                shared_misses=shared,all_miss_extra=frequent,tail_miss_extra=rare,sd_slow=stress,
                extra_per_descriptor=post,combined_with_128_extra_per_lookup=combined,
                cold_jobs_per_step=alt["terms"]["cold_jobs"]/508,
                net_budget_count=nominal["mean_ms"]/MS)
            for key,value in dict(saved_ms=nominal["mean_ms"],wins=nominal["improved"],
                    vs_aligned_ms=variants[mode]["vs_aligned"]["mean_ms"],
                    all_128_ms=shared["all"]["saved_ms"],descriptor_16_ms=post[16],
                    manual_vs_193_ms=crossing["mean_ms"],seams=alt["terms"]["crossing"]).items():
                metrics[f"{donor}_{mode}_{key}"]=value
        if get("tail219")["admissions"]!=get("pocket219")["admissions"]:
            raise ValueError("address change altered the landing sequence")
        for a,b in zip(get("tail219")["rows"],get("pocket219")["rows"],strict=True):
            if a[1:]!=b[1:]:
                raise ValueError("different demand or PI count")
        levels={cap:compare(old,get("tail"+str(cap),"paired")) for cap in LEVELS}
        results[donor]=dict(reference=get(DEFAULT,summary=True),plans=variants,ladder=levels,
                edges={e:gain(get(DEFAULT,"edges",wire=e),get("tail219","edges",wire=e))
                       for e in ("early","late")},only_placement=compare(get("tail219"),get("pocket219")),
                manual_213_vs193=gain(get("seven193","split",wire="-1"),get(DEFAULT,"split",wire="-1")))
    return dict(units="Positive ms saved vs 213 unless otherwise indicated, per decode position.",
                placements=plans,scenarios=results),metrics


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    directory=parser.parse_args().directory
    data,metrics=score(directory)
    for file,record in (("score.json",data),("tracking-metrics.json",metrics)):
        (directory/file).write_text(json.dumps(record,allow_nan=False,indent=2)+"\n")
    print(json.dumps(metrics))


if __name__=="__main__":
    main()


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.47
