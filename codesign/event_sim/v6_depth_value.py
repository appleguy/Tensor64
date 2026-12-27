"""Decompose the demand cost of shortening v6 pre-router lists.

Issue from prior observations only. Controls, slates and per-step accounting
are shared with v6_feedback. Positive net means adaptive beat fixed eight.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

from . import v6_discovery as d
from . import v6_feedback as fb
from .buffer_feedback import Limit, after
from .sc64_tail.feedback_score import BLOCKS, OBSERVE, PATTERNS
from .v6_prefetch_table import PATCH
from .v6_schedule import MS, LAYERS, summarize
from .v6_window import window

POOL = "full_usb"
SOURCE = {"r":"route","j":"jump","c":"contiguous"}
PAIR = ((0,1),(3,2))
COLUMNS = ("transport","demand8","deeper","host","ring","decision","net")
POLICY = "ready4"


def inputs(root):
    def read(rel):
        return json.loads((root/"console-cycle-20261227/search"/rel).read_bytes())
    # Keep the old 48 cells as they were, including the 128 Count estimate.
    prior = {}
    for key,name in SOURCE.items():
        data = read("feedback/"+name+".json")
        prior[key] = {s:{t:{p:rows[p]["mean"] for p in ("fixed8",POLICY)}
                         for t,rows in scenarios.items()} for s,scenarios in data["summary"].items()}
    return dict(**d.inputs(root),prior=prior)


def observed_blocks(score):
    """Validate each archived choice against the preceding first read."""
    blocks = []
    if len(score["cases"]) != 32:
        raise ValueError("expected four eight-window blocks")
    for b,policy in enumerate(BLOCKS):
        state = Limit(8)
        rows = score["cases"][8*b:8*b+8]
        for mode,row in zip(PATTERNS,rows,strict=True):
            if (row["issued"],row["clean"],row["pattern"],row["policy"]) != (
                    state.count,state.clean,mode,policy):
                raise ValueError("choice depends on more than previous observation")
            state = after(state,row["ready"],8,probe=4,direct=True) if policy==POLICY else Limit(8)
            if (state.count,state.clean)!=(row["next_n"],row["next_clean"]):
                raise ValueError("wrong state transition")
        blocks.append(rows)
    return blocks


def marginal(x,y,seventh,prices,i):
    """Compare one layer at n against 8. Isolate page 8 with 7 as anchor."""
    n = len(y["requests"])
    if not 1 <= n <= 8 or y["requests"]!=x["requests"][:n] or y["mask"]!=x["mask"]%(1<<n):
        raise ValueError("changed prefix prediction")
    menu = prices["prefix"]
    diff = menu[y["code"]]-menu[x["code"]]
    eighth = menu[seventh["code"]]-menu[x["code"]] if n < 8 else 0
    host = x["host"]-y["host"]
    body = prices["body"][i]
    ring = x["ticks"]-y["ticks"] - (body[8]-body[n]) + diff - host
    hit = n < 8 and x["mask"] & 128 != 0
    if not hit and eighth:
        raise ValueError("value assigned to unused page")
    return dict(skipped8=int(n<8), useful8=int(hit), second8=int(hit and x["requests"][7]%2),
                skipped_more=max(0,7-n), useful_more=(x["mask"]&127).bit_count()-
                (y["mask"]&127).bit_count(), demand8=eighth, deeper=diff-eighth, host=host, ring=ring)


class Prompt:
    """Cache route response only by a complete, causally selected sequence."""
    def __init__(self, model, hold, variant, refs):
        pins,self.plan = d.control(model,hold,POOL,8)
        self.fold = model.fold(hold,pins)
        self.model,self.variant,self.hold = model,variant,hold
        self.normal = model.costs(variant)
        self.refs = refs
        self.count = len(refs)
        self.cache = {}
        self.base = self.run(((8,)*LAYERS,)*self.count)
        self.seven = self.run(((7,)*LAYERS,)*self.count)

    def run(self, selection):
        out = self.model.replay(self.fold,dict(self.plan,counts_by_step=selection),self.variant)
        if out["pages"] != 77 or out["posted"]!=out["observed"] or out["rdram"]+8 > 8<<20:
            raise ValueError("different allocation or incomplete demand")
        return out

    def compare(self, selection):
        if selection in self.cache:
            return self.cache[selection]
        run = self.seven if all(n==7 for row in selection for n in row) else (
            self.base if all(n==8 for row in selection for n in row) else self.run(selection))
        rows = []
        for a,b,c in zip(self.base["layers"],run["layers"],self.seven["layers"],strict=True):
            delta = Counter()
            for i,(x,y,z) in enumerate(zip(a,b,c,strict=True)):
                delta.update(marginal(x,y,z,self.normal,i))
            rows.append(dict(delta))
        self.cache[selection] = (rows,run["wraps"]-self.base["wraps"])
        return self.cache[selection]

    def price(self, selected, windows):
        rows,wraps = self.compare(selected)
        out = []
        for j,rec in enumerate(rows):
            token = windows[j*LAYERS:(j+1)*LAYERS]
            base = self.refs[j]+self.base["ticks"][j]
            delta = Counter(rec)
            for i,(n,control,test,fee) in enumerate(token):
                if selected[j][i]!=n:
                    raise ValueError("mismatched selection")
                base += control-self.normal["body"][i][8]
                delta["transport"] += control-test
                delta["decision"] += fee
            gain = (delta["transport"]-delta["demand8"]-delta["deeper"]+
                    delta["host"]+delta["ring"]-delta["decision"])
            out.append(dict(delta,net=gain,fixed=base,alternative=base-gain,hold=self.hold))
        return out,wraps


def group(results):
    rows = [r for seq,_ in results for r in seq]
    n = len(rows)
    def total(k):
        return sum(r[k] for r in rows)
    skips = total("skipped8")
    gain = total("net")
    return dict(steps=n,wrap_delta=sum(v for _,v in results),
                **{k:total(k) for k in ("skipped8","useful8","second8","skipped_more","useful_more")},
                **{k+"_ms":total(k)*MS/n for k in COLUMNS},
                demand_ms_per_skip=total("demand8")*MS/skips if skips else None,
                net_per_8_ms=gain*MS*8/(n*LAYERS),
                win=sum(r["net"]>0 for r in rows),loss=sum(r["net"]<0 for r in rows),
                per_hold_ms=[mean(r["net"] for r in seq)*MS for seq,_ in results],
                added_ms=summarize([-r["net"]*MS for r in rows]),
                fixed=summarize([r["fixed"]*MS for r in rows]),
                alternative=summarize([r["alternative"]*MS for r in rows]))


def split(vals):
    return tuple(tuple(vals[i:i+LAYERS]) for i in range(0,len(vals),LAYERS))


def measured(prompts, outer, inner, phase):
    # Only rotate the route alignment to a validated, reset block. Never
    # regenerate a policy from the routed keys or a later observation.
    seq = [(b["issued"],a["elapsed"],b["elapsed"],0) for a,b in zip(outer,inner,strict=True)]
    result = []
    stage = removed = 0
    for p in prompts:
        w = [seq[(k+phase)%8] for k in range(p.count*LAYERS)]
        result.append(p.price(split([t[0] for t in w]),w))
        for k,(n,*_) in enumerate(w):
            i = (k+phase)%8
            stage += outer[i]["stage"]-inner[i]["stage"]
            removed += 8-n
    summary = group(result)
    # If physical staging replaces the adapter's per-page patch, keep
    # the independent post-confirmation remap. Never charge a second post.
    summary["stage_instead_of_patch_ms"] = summary["net_ms"]+(stage-removed*PATCH)*MS/summary["steps"]
    return summary

def simulate(prompts, prices, traces, fee, policy=POLICY):
    windows = [p["windows"] for p in prices]
    rows = []
    for p,modes in zip(prompts,traces,strict=True):
        selected = fb.actions(fb.POLICIES[policy],modes,windows)
        w = []
        for j,s in enumerate(selected):
            for i,n in enumerate(s):
                body = prices[modes[j*LAYERS+i]]["body"][i]
                w.append((n,body[8],body[n],fee))
        rows.append(p.price(selected,w))
    return group(rows)


def mixed(base, service, samples, deadline=None):
    """Shorten the available overlap by delaying media, keeping the CPU,
    PI, publication, and legal observation calendar fixed. Only 7/8 observed.
    """
    rows = []
    for plan in base:
        lead = plan["count"] if deadline is None else deadline
        start = plan["count"]-lead
        if start < 0:
            raise ValueError("horizon exceeds the available body")
        values = [None]*7
        for n in (7,8):
            r = window(service,plan,n,"nominal",endpoints=[t+start for t in samples[n]])
            if r["ready"] < 7:
                raise ValueError("requires an unmeasured shorter list")
            values.append(r)
        rows.append(values)
    return dict(windows=rows,body=[[w and w["count"] for w in row] for row in rows])


def sampled_media(blocks, a, b):
    paired = blocks[a]+blocks[b]
    return {mode:{n:[round(mean(col)) for col in zip(*(r["ends"] for r in paired
                                  if r["pattern"]==mode and r["issued"]==n),strict=True)]
                  for n in (7,8)} for mode in "jc"}


def check_saved(row, frozen, fee):
    fixed = row["fixed"]["mean"]
    original = row["alternative"]["mean"]+(fb.CONTROL-fee)*MS*LAYERS
    if abs(fixed-frozen["fixed8"])>1e-7 or abs(original-frozen[POLICY])>1e-7:
        raise ValueError("original scenario changed")


def study(stream, data):
    blocks = observed_blocks(data["score"])
    metrics = data["score"]["metrics"]
    fee = metrics["ready4_mean_decision"]
    static = metrics["fixed8_mean_decision"]
    arms,_ = d.read_trace(stream)
    services = [d.Service(**dict(s,pi={int(k):v for k,v in s["pi"].items()}))
                for s in data["services"]]
    args = (list(arms[8,"free"].values()),services,data["transport"])
    models = {key:d.Model(*args,media=data["media"][key]) for key in SOURCE}
    model = models["r"]
    report = dict(profiles={},decision=fee,static=static,metrics={})
    results = report["metrics"]
    for variant,service in zip(d.PROFILES,services,strict=True):
        if service.name!=variant:
            raise ValueError("service profile order")
        prompts = [Prompt(model,i,variant,refs)
                   for i,refs in enumerate(data["reference"][POOL][variant])]
        if sum(p.count for p in prompts)!=535:
            raise ValueError("incomplete route set")
        v = report["profiles"][variant] = dict(blocks=[],prior={},mixed={},dwell={},equal_share={})
        for a,b in PAIR:
            pair = [measured(prompts,blocks[a],blocks[b],phase) for phase in range(8)]
            v["blocks"].append(pair)
            results[f"{variant}_pair{a}_net_ms"] = pair[0]["net_ms"]
            results[f"{variant}_pair{a}_useful"] = pair[0]["useful8"]
        for key,m in models.items():
            prices = [m.costs(variant+t) for t in d.STRESS]
            group_rows = v["prior"][key] = {}
            for name in fb.PATTERNS:
                modes = [fb.trace(name,p.hold,p.count) for p in prompts]
                row = simulate(prompts,prices,modes,fee)
                check_saved(row,data["prior"][key][variant][name],fee)
                row["original_delta_ms"] = row["net_ms"]-(fb.CONTROL-fee)*MS*LAYERS
                row["matched_decision_ms"] = row["net_ms"]+static*MS*LAYERS
                group_rows[name] = row
                results[f"{variant}_{key}_{name}_ms"] = row["net_ms"]
        # Continuous state within each prompt. Change only duration and
        # severity, rotating the starting point independently of all routes.
        route = [model.costs(variant+t) for t in d.STRESS]
        for stress in (1,2):
            spans = v["dwell"][stress] = {}
            for span in (1,2,3,4,8,12,24,48,96):
                cycle = (0,)*(96-span)+(stress,)*span
                modes = [[cycle[(k+7*p.hold)%96] for k in range(p.count*LAYERS)] for p in prompts]
                spans[span] = simulate(prompts,route,modes,fee)
            equal = v["equal_share"][stress] = {}
            # At exactly half exposure vary only the persistence of stress.
            # Pair opposite starting modes so finite prompt tails cancel.
            for span in (1,2,3,4,8,12,24,48,96):
                modes = [[stress*((k+7*p.hold)//span%2) for k in range(p.count*LAYERS)]
                         for p in prompts]
                opposite = [[stress-i for i in t] for t in modes]
                pair = [simulate(prompts,route,s,fee) for s in (modes,opposite)]
                equal[span] = dict(mean_ms=mean(r["net_ms"] for r in pair),
                                   phases_ms=[r["net_ms"] for r in pair])
        # Measured media lengths on the mixed pattern. These are imposed
        # timing sensitivities, not the actual source order of a v6 layer.
        for a,b in PAIR:
            samples = sampled_media(blocks,a,b)
            schedules = v["mixed"][a] = {}
            modes = [[int(PATTERNS[k%8]=="c") for k in range(p.count*LAYERS)] for p in prompts]
            for horizon in (2120000,2140000,OBSERVE,2160000,2170000,2180000,None):
                prices = [mixed(route[0]["attention"],service,samples[key],horizon) for key in "jc"]
                schedules[horizon or "coupled"] = simulate(prompts,prices,modes,fee)
            results[f"{variant}_coupled{a}_ms"] = schedules["coupled"]["net_ms"]
            # Conservative nominal check across all observed fixed windows,
            # using the latest endpoint bound rather than midpoint service.
            latest = max(r["bounds"][-1][1] for r in blocks[a])
            schedules["minimum_slack_count"] = min(t["count"] for t in route[0]["attention"])-(
                latest+service.visibility)
        v["all_seven"] = simulate(prompts,route,[[0]*(p.count*LAYERS) for p in prompts],0,"fixed7")
        results[variant+"_demand_per_skip"] = v["all_seven"]["demand_ms_per_skip"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root = parser.parse_args().root
    score = json.loads((root/"console-cycle-20261227/search/controller/measured/score.json").read_bytes())
    print(json.dumps(study(sys.stdin,dict(inputs(root),score=score))))


if __name__=="__main__":
    main()
