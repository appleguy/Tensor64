"""Bind HVS once on the common Held b39 boundary, then transfer it to Broad64."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, median
import sys
from types import ModuleType

WORK = "trial-dlq.12.45.24.268"
PIN = "a707b0efe92cbf5b75d52cd0e6c82eeeb0810a375c6ebf9fca3ddbb571de1b9b"
ARMS = "prt"
PAIRS = ("pr","rt","pt")
POOLS = ("held","split")
HZ = 46875000
MS = 1000/HZ


def require(valid, why):
    if not valid:
        raise ValueError(why)


def controls(scored):
    require(scored["rom_zhash"]==scored["zhash"]==PIN and scored["target"]=="haidass-vocab-sum"
            and scored["evidence"]=="MEASURED-PHYS" and scored["hz"]==HZ, "wrong capture")
    rows = [c for c in scored["cases"] if not c["warmup"]]
    require("".join(r["arm"] for r in rows)=="ptrtrprpt" and len(rows)==9, "changed triplets")
    for arm in ARMS:
        require(median(c["wall"] for c in rows if c["arm"]==arm)==scored["clocks"][arm]["wall"],
                "changed service")
    return rows


def reference(old,pool):
    family = old["programs"][pool]
    mode = "closed" if pool=="held" else "rolling"
    selected = [x for x in family["cases"] if x["arm"]=="p"]
    middle = sorted(selected,key=lambda c:c[mode]["wall"])[1]
    require(middle[mode]["wall"]==family["summary"][mode]["p"]["wall"]
            and middle["prompt"]["wall"]==family["summary"]["prompt"]["p"]["wall"],
            "ambiguous prior profile")
    return dict(id=middle["id"],wall=middle[mode]["wall"],prompt=middle["prompt"]["wall"],
                entry=middle[mode]["entry"],epoch=family["epoch"])


def direct(old, observation, ref):
    """Replace only the old nine-band p opening in step 13, no repetition."""
    turn = next(t for t in old["turns"] if t["id"]=="b39")
    require((turn["prompt"],turn["generated"])==(27,16), "wrong b39")
    base = turn["held"]["assignments"][str(ref["id"])]["wall"]
    epoch,unchanged = ref["epoch"],ref["wall"]-ref["entry"]
    require(epoch==old["direct"]["epoch"] and unchanged>0, "old seam")
    cases = {}
    for c in controls(observation):
        delta = c["wall"]-ref["entry"]
        cases[c["id"]] = dict(arm=c["arm"],paid=c["wall"],delta=delta,b39=base+delta,
                              sample=epoch+c["wall"]+unchanged,mean_change_ms=delta*MS/64)
    pairs = {}
    for a,b in PAIRS:
        diffs = []
        for pair in observation["pairs"][a+"_minus_"+b]:
            left,right = (cases[i] for i in pair["ids"])
            gap = left["sample"]-right["sample"]
            require(gap==left["b39"]-right["b39"]==pair["wall"], "direct transfer")
            diffs.append(gap)
        pairs[a+b]=diffs
    return dict(prior_b39=base,prior_sample=epoch+ref["wall"],epoch=epoch,
                prior_window=ref["entry"],remaining=unchanged,cases=cases,pairs=pairs)


def cases_for(head,prompt,case,model,calibration,closed):
    """Keep one profile coherent. No extra polling inside the sums-only CPU fold."""
    def run(**options):
        return h.simulate(head,model,exact=closed,**options)
    result = dict(main=run(),prompt=h.simulate(prompt,model,shared=True))
    if closed:
        result["rolling"] = h.simulate(head,model)
    for bound in ("lower","upper"):
        alternate,count = h.observed_wire(head,calibration["wires"],bound,closed)
        result[bound] = h.simulate(alternate,model,exact=closed)|count
    result["inside"] = run(inner=case["arm"]!="t")
    for ratio in (90,110,125):
        result["wire"+str(ratio)] = run(wire_pct=ratio)
    for extra in (25,100):
        result["fold"+str(extra)] = run(fold_pct=extra)
    return dict(id=case["id"],arm=case["arm"],modes=result)


def profile_summary(cases,groups,tag):
    values = {c["id"]:c["modes"][tag] for c in cases}
    profiles = {}
    for arm in ARMS:
        rows = [values[g[arm]] for g in groups]
        profiles[arm] = {k:median(r[k] for r in rows) for k in sorted(rows[0])}
    gains = {}
    for a,b in PAIRS:
        shifts = [values[g[a]]["wall"]-values[g[b]]["wall"] for g in groups]
        gains[a+b] = dict(median=median(shifts),pairs=shifts)
    return dict(profiles=profiles,gains=gains)


def changed(base, new, ref, later, header):
    delta = new["main"]["wall"]-ref["wall"]
    prompt = new["prompt"]["wall"]-ref["prompt"]
    return dict(wall=base["wall"]+later*delta,with_prompt=base["with_prompt"]+later*delta+prompt,
                first_decode=base["first_decode"]+delta,ttft=base["ttft"]+prompt,
                content=base["content"]+header*delta+prompt)


def compose(previous,raw,programs,groups):
    turns = []
    for t,facts in zip(previous["turns"],raw,strict=True):
        row = {key:t[key] for key in ("id","prompt","generated","reason")}
        require(all(row[k]==facts[k] for k in row), "changed request")
        for pool,p in programs.items():
            ref = p["reference"]
            prior = t[pool]["assignments"][str(ref["id"])]
            shifts = {s["id"]:changed(prior,s["modes"],ref,t["generated"]-1,facts["header"])
                      for s in p["cases"]}
            savings = {a+b:[shifts[g[a]]["wall"]-shifts[g[b]]["wall"] for g in groups]
                       for a,b in PAIRS}
            row[pool] = dict(prior=prior,assignments=shifts,paired=savings)
        turns.append(row)
    require(len(turns)==64 and sum(r["generated"] for r in turns)==1273
            and sum(r["prompt"] for r in turns)==1830 and sum(r["reason"]=="cap" for r in turns)==1,
            "incomplete Broad64")
    return turns


def after_wire(head):
    """Loose upper bound for an SP/CPU-only change after any paid opening.

    The opening joins its last PI. All remaining wire intervals serialize.
    The sample follows the last score. All intervening useful work, reads
    of status, register writes and final acknowledgement are relaxed.
    """
    remainder = head["wall"]-head["entry"]-head["wired"]-head["sample"]
    require(remainder>=0, "PI occupancy exceeds the head")
    return remainder


def summarize(turns,pool,program,groups):
    pop = [t[pool] for t in turns]
    prior = mean(t["prior"]["wall"] for t in pop)*MS
    prior_all = mean(t["prior"]["with_prompt"] for t in pop)*MS
    out = dict(hvp_ms=prior,hvp_all_ms=prior_all)
    for arm in ARMS:
        for key in ("wall","with_prompt","ttft","first_decode","content"):
            means = [mean(t["assignments"][g[arm]][key] for t in pop)*MS for g in groups]
            out[arm+"_"+key+"_ms"]=median(means)
        out[arm+"_vs_hvp_ms"] = prior-out[arm+"_wall_ms"]
        out[arm+"_vs_hvp_all_ms"] = prior_all-out[arm+"_with_prompt_ms"]
        out[arm+"_beats_hvp"] = sum(median(t["assignments"][g[arm]]["wall"] for g in groups)
                                     < t["prior"]["wall"] for t in pop)
        current = [r["modes"]["main"] for r in program["cases"] if r["arm"]==arm]
        out[arm+"_headroom_ms"] = median(after_wire(v) for v in current)*MS*1209/64
        out[arm+"_wire_share"] = median(v["wired"]/(v["wall"]-v["entry"]-v["sample"])
                                      for v in current)
        service = program["summary"]["main"]["profiles"][arm]
        for key in ("late","late_count","peak","wires","commands","folds","entry","drain",
                    "nested","wait","wired","wall"):
            out[arm+"_head_"+key]=service[key]
    for a,b in PAIRS:
        tag = a+b
        pairmeans = [mean(t["paired"][tag][j] for t in pop)*MS for j in range(3)]
        requests = [median(t["paired"][tag])*MS for t in pop]
        out[tag+"_min_ms"],out[tag+"_max_ms"] = min(requests),max(requests)
        out[tag+"_pair_low_ms"],out[tag+"_pair_high_ms"] = min(pairmeans),max(pairmeans)
        out[tag+"_wins"] = sum(v>0 for v in requests)
        out[tag+"_losses"] = sum(v<0 for v in requests)
        out[tag+"_with_prompt_ms"] = median(mean(t["assignments"][g[a]]["with_prompt"]-
                  t["assignments"][g[b]]["with_prompt"] for t in pop)*MS for g in groups)
    for mode,q in program["summary"].items():
        count = 1 if mode=="prompt" else 1209/64
        for tag,delta in q["gains"].items():
            out[mode+"_"+tag+"_ms"] = delta["median"]*MS*count
        for a in ARMS:
            wall = q["profiles"][a]["wall"]
            base = program["reference"]["prompt" if mode=="prompt" else "wall"]
            out[mode+"_"+a+"_vs_hvp_ms"]=(base-wall)*MS*count
            if mode=="lower":
                out[a+"_same_size"]=q["profiles"][a]["transferred"]
    return out

def evaluate(data,workers,check):
    global h
    h = ModuleType("codesign.event_sim.haidass_vocab_pipeline_calendar")
    sys.modules[h.__name__] = h
    h.__package__ = "codesign.event_sim"
    exec(compile(data.pop("pipeline"),"<.242>","exec"),vars(h))
    h.configure(data)
    inc,obs = data["incumbent"],data["receipt"]
    require(inc["work"]==h.WORK and inc["zhash"]==h.PIN and inc["hz"]==HZ, "stale HVP")
    rows = controls(obs)
    groups = obs["groups"]
    # p/r/t all run the previous-band finish. HVP calls this schedule p.
    waves = {r["id"]:h.profiles(dict(r,arm="p")) for r in rows}
    programs,headline = {},{}
    for pool in POOLS:
        ref = reference(inc,pool)
        head,epoch,baseline,_ = h.prepare_head(pool,data)
        old = inc["programs"][pool]
        require(epoch==ref["epoch"] and old["baseline"]==baseline, "incompatible body")
        prompt,prior = h.prompt_head(head,data["prior"]["plans"][pool],data["packets"][pool])
        require(prior==old["old_prompt"], "incompatible prompt")
        if pool=="held":
            h.placement(head,obs)
            matched = direct(inc,obs,ref)
            pilot = {r["id"]:h.audit_model(head,r,waves[r["id"]]) for r in rows}
        cases = [cases_for(head,prompt,r,waves[r["id"]],pilot[r["id"]],pool=="held")
                 for r in rows]
        summary = {tag:profile_summary(cases,groups,tag) for tag in cases[0]["modes"]}
        programs[pool] = dict(reference=ref,cases=cases,summary=summary)
    turns = compose(inc,data["turns"],programs,groups)
    metrics = dict(hz=HZ,turns=64,later=1209,positions=216,direct_prior=matched["prior_sample"],
                   bands=288,head_bytes=288*h.BAND,sp_return_p=288*8192,sp_return_t=288*512,
                   commands_p=288*16,commands_r=288,commands_t=288)
    for key,changes in matched["pairs"].items():
        metrics["direct_"+key]=median(changes)
    for arm in ARMS:
        matched_cases = [matched["cases"][g[arm]] for g in groups]
        for k in ("b39","sample","mean_change_ms"):
            metrics["direct_"+arm+"_"+k] = median(c[k] for c in matched_cases)
        for name in ("boundary","inner"):
            if arm=="t" and name=="inner":
                continue
            metrics["pilot_"+arm+"_"+name] = median(pilot[g[arm]]["residual"][name] for g in groups)
    for pool in POOLS:
        values = summarize(turns,pool,programs[pool],groups)
        require(abs(values["hvp_ms"]-inc["metrics"][pool+"_pipeline_wall_ms"])<1e-6
                and abs(values["hvp_all_ms"]-inc["metrics"][pool+"_pipeline_with_prompt_ms"])<1e-6,
                "old control did not reproduce")
        metrics.update({pool+"_"+k:v for k,v in values.items()})
        headline[pool] = {k:values[k] for k in ("hvp_ms","p_wall_ms","r_wall_ms","t_wall_ms",
                          "main_pt_ms","main_rt_ms","t_vs_hvp_ms","t_with_prompt_ms")}
    if check:
        return headline
    profiles = {i:dict(a,waves=[asdict(w) for w in a["waves"]]) for i,a in waves.items()}
    return dict(work=WORK,evidence="SIM-UNVALIDATED",hz=HZ,prior=inc["work"],
                rom_zhash=PIN,headline=headline,direct=matched,programs=programs,
                groups=groups,profiles=profiles,pilot=pilot,turns=turns,metrics=metrics)


def main():
    from . import haidass_qkv_reuse as q, haidass_decode_reissue as d
    from . import haidass_vocab_calendar as c, haidass_vocab_issue as v
    from . import haidass_vocab_pipeline_calendar as previous
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=(1,2),default=2)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    root = (Path(__file__).resolve().parents[3]/q.ROOT).parents[2]
    project = root/d.WORKSPACE/"head"
    pipeline = project/"physical/pipeline/physical"
    read = lambda folder: json.loads((folder/"score.json").read_text())
    turn = root/"prefill/reuse/checkpoints/turn"
    sys.path.insert(0,str(turn))
    import turn as t
    data = t.prepare(turn)
    packets = json.loads((root/"prefill/staged-20261228/head.json").read_text())
    data.update(haidass_decode_reissue=Path(d.__file__).read_text(),
                haidass_vocab_issue=Path(v.__file__).read_text(),calendar=Path(c.__file__).read_text(),
                pipeline=Path(previous.__file__).read_text(),old=read(project),
                prior=read(project/"physical/calendar"),incumbent=read(pipeline/"calendar"),
                receipt=read(pipeline/"sum/physical"),packets={p:packets[p]["packets"] for p in POOLS})
    result = t.r.remote(data,args.workers,args.check,entry=Path(__file__))
    if not args.check:
        folder = pipeline/"sum/calendar"
        folder.mkdir(exist_ok=True)
        (folder/"score.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result if args.check else result["headline"]))


if __name__=="__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.268
