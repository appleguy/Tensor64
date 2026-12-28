"""Price extra cart pages alongside the first-band RDRAM cache.

An SD read can fill a cart page. An RDRAM hit can remove a PI request.
Neither implies the other. Replay identical input histories and use the real
first-read gate of each eight-descriptor publication. No SD or PI rate is
inferred from the number of retained pages.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import accumulate, product
import json
from math import isclose
from pathlib import Path
from statistics import mean

from .v6_cache_map import PLANS
from .v6_cache_search import DONORS
from .v6_prefetch_table import PATCH
from .v6_schedule import BUNDLE, LAYERS, MS, PI_PAGE_BYTES, prefix_memory

FIXED = 69
WIDTH = 8
DEPTH = 64
WRAP = 350
FIRST = 0x02540000
PAGES = 62
STEPS = (1,2,4,8,12,16,20,24,32,48,64,80,96)


def read(p):
    return json.loads(p.read_bytes())


def map_name(key):
    if key == "0":
        return "anchored_plus4096"
    return "seam63" if key == "63" else "tight_plus1024"


def addresses(geometry, count):
    """Fold-specific rank never changes the reserved physical addresses."""
    if not 0 <= count <= PAGES + 1:
        raise ValueError("prefix capacity")
    extra = [FIRST + i*PI_PAGE_BYTES for i in range(min(count,PAGES))]
    if count > PAGES:
        extra.append(FIRST-PI_PAGE_BYTES)
    plan = prefix_memory(geometry["occupied_extents"], extra)
    if len(plan["pins"]) != FIXED+count:
        raise ValueError("wrong legacy capacity")
    return plan


def verify_geometry(g):
    """Account for each matrix and the seam before enabling any new pins."""
    total = pieces = 0
    occupied = []
    if len(g["layers"]) != LAYERS:
        raise ValueError("incomplete model")
    for layer in g["layers"]:
        m = layer["matrices"]
        for k, expected in (("q",331776),("k",110592),("v",208896),("o",331776)):
            n, runs = m[k]
            if n != expected or n != sum(width for _,width in runs):
                raise ValueError("wrong matrix size")
            for start,width in runs:
                end = start+width
                if (not 0 < width <= 65536 or (start|end)&7 or
                        start//PI_PAGE_BYTES != (end-1)//PI_PAGE_BYTES):
                    raise ValueError("unsupported PI cut")
                if occupied and start == occupied[-1][1]:
                    occupied[-1][1] = end
                else:
                    occupied.append([start,end])
            total += n
            pieces += len(runs)
        if layer["q0"] != m["q"][1][:1] or layer["q0"][0][1] != 27648:
            raise ValueError("first query crosses a page")
    if (total != g["pi_bytes"] or pieces != g["requests"] or occupied != g["occupied_extents"]):
        raise ValueError("cart placement and PI cuts disagree")


def bind_members(plan, members, *, seam=False):
    """Use the first 62 physical destinations unchanged in the two-extent arm."""
    result = {}
    for i, ((layer,key,address,sector),dest) in enumerate(zip(members,plan["pins"],strict=True)):
        if seam and i == FIXED+PAGES and address == 0x02d00000:
            address = FIRST-PI_PAGE_BYTES
        if (not 0 <= layer < LAYERS or not 0 <= key < 24 or (layer,key) in result
                or address != dest or sector != (24*layer+key)*BUNDLE):
            raise ValueError("pin identity, extent or source changed")
        result[layer,key] = address
    return result


def check_routes(pins, tape, key, plan):
    """Reconstruct each physical destination and require a joined first use."""
    lazy = key == "retain"
    shift = PAGES if key == "cursor62" else 0
    maps = [bind_members(plan,m,seam=key=="63") for m in tape["pins_by_fold"]]
    if any(list(mapping) != [tuple(v[:2]) for v in other[:len(mapping)]]
           for mapping,other in zip(maps,pins["schedules"]["63"]["pins_by_fold"],strict=True)):
        raise ValueError("prefix choice changed across maps")
    fees, landings, uses = [], Counter(), Counter()
    replay = []
    for j, ((fold,step),(f,s,layers)) in enumerate(zip(pins["positions"],tape["rows"],strict=True)):
        if (f,s) != (fold,step) or len(layers) != LAYERS:
            raise ValueError("positions differ")
        if step == 1:
            mapping = maps[f]
            valid = set(list(mapping)[:FIXED] if lazy else mapping)
            cursor = 0
            observed = {}
        deep = wraps = checks = fills = 0
        for layer,(keys,depth,first,slate) in enumerate(layers):
            if (first != cursor or len(slate) != WIDTH or len(set(keys)) != 4 or
                    keys != pins["schedules"]["0"]["rows"][j][2][layer][0]):
                raise ValueError("wrong issue phase or routed ranks")
            wraps += (first+shift)%DEPTH + WIDTH > DEPTH
            next_page = [int((layer,k) in valid) for k in range(24)]
            arrivals = []
            reads = []
            for idx,(k,page) in enumerate(slate):
                if page != next_page[k] or not 0 <= page < 4:
                    raise ValueError("missing prefix or duplicate read")
                next_page[k] += 1
                deep += page >= 2
                checks += page == 0
                if lazy and page == 0 and (layer,k) in mapping:
                    if (layer,k) in valid:
                        raise ValueError("filled a valid pin")
                    address = mapping[layer,k]
                    arrivals.append([idx,k,address,first+idx+1,first+WIDTH,(layer*24+k)*BUNDLE])
                    landings[f,layer,k] += 1
                    fills += 1
                else:
                    address = plan["early"][idx]
                reads.append(address)
            if len(set(reads)) != WIDTH or [next_page[k] for k in keys] != depth:
                raise ValueError("overlapping destinations or different rank depth")
            if lazy:
                # Pending reads are not available to the admission loop above.
                # Compare to the first legal observed HEAD, not the end of DAT.
                if arrivals != tape["early_landing"][j][layer]:
                    raise ValueError("readiness or destination changed")
                prior = [[k,mapping[layer,k],observed[layer,k]]
                         for k in keys if (layer,k) in observed]
                if sorted(prior) != sorted(tape["prior_fill_consumers"][j][layer]):
                    raise ValueError("missing prior join")
                for idx,k,address,required,head,sector in arrivals:
                    if required > head:
                        raise ValueError("premature HEAD")
                    observed[layer,k] = required
                    valid.add((layer,k))
                for k in keys:
                    if (layer,k) in observed:
                        uses[f,layer,k] += 1
            cursor = first + WIDTH + 40-sum(depth)
        tariff = (16*checks + 128*fills + 192*(step==1)) if lazy else 0
        fees.append([PATCH*deep,WRAP*wraps,tariff])
        replay.append([f,s,cursor+shift,fills])
    if any(n != 1 for n in landings.values()):
        raise ValueError("multiple admissions of an immutable prefix")
    return dict(fees=fees, lifecycle=replay, landings=len(landings), uses=sum(uses.values()),
                unused=sum(uses[k]==0 for k in landings),
                ext_by_fold=[[[layer,k,where] for (layer,k),where in list(m.items())[FIXED:]]
                             for m in maps])


def crossing(seq):
    """Return both first and sustained breakeven in the observed reply only."""
    first = next((i for i,x in enumerate(seq,1) if x >= 0),None)
    last_loss = max((i for i,x in enumerate(seq,1) if x < 0), default=0)
    return first, last_loss+1 if last_loss < len(seq) else None


def series(positions, gains, startup, prompts):
    """All d positions are post-prefill. Include the first generated ID separately."""
    costs = defaultdict(list)
    for (f,s),g in zip(positions,gains,strict=True):
        if s != len(costs[f])+1 or prompts[f]+s+1 > 128:
            raise ValueError("invalid c128 decode position")
        costs[f].append(g)
    totals = []
    for f,values in costs.items():
        cumulative = [x-startup[f] for x in accumulate(values)]
        first, durable = crossing(cumulative)
        totals.append(dict(fold=f,prompt=prompts[f],steps=len(values),
                           fill_ms=startup[f]*MS,first=first,durable=durable,
                           first_generated=None if first is None else first+1,
                           first_step_ms=cumulative[0]*MS,net_ms=cumulative[-1]*MS,
                           mean_ms=cumulative[-1]*MS/len(values),cumulative_count=cumulative))
    each = [g - (startup[f] if s == 1 else 0) for (f,s),g in zip(positions,gains,strict=True)]
    short = {}
    for point in STEPS:
        available = [v["cumulative_count"][point-1]*MS for v in totals if v["steps"]>=point]
        if available:
            short[point]=[len(available),mean(available),min(available),max(available)]
    return dict(steady_ms=mean(gains)*MS,paid_ms=mean(each)*MS,folds=totals,
                wins=sum(x>0 for x in each),ties=each.count(0),prefix_ms=short)


def calculate(wide, iteration):
    pins, body, lazy, source = [read(wide/name/"price.json") for name in
                               ("tight-pins","tight-body","retain","source")]
    replay = read(wide/"prefix-cases.json")
    baseline = read(iteration/"decision.json")["paired"]
    physical = read(wide/"combine/physical/score.json")["replay"]["shift"]
    positions = pins["positions"]
    if not positions == body["positions"] == replay["cohort"] == lazy["positions"]:
        raise ValueError("different decode histories")
    if (pins["input_ids"] != lazy["input_ids"] or
            pins["schedules"]["0"]["rows"] != lazy["schedules"]["0"]["rows"]):
        raise ValueError("on-use control mismatch")
    inputs = {**pins["schedules"],"retain":lazy["schedules"]["62"],
              "cursor62":pins["schedules"]["62"]}
    ledger, maps = {}, {}
    for key, tape in inputs.items():
        geometry = body["geometry"][map_name(key)]
        verify_geometry(geometry)
        count = len(tape["pins_by_fold"][0])-FIXED
        plan = addresses(geometry,count)
        if plan["early"] != pins["cart"]["early_destinations"]:
            raise ValueError("changed transient slate")
        maps[key] = plan
        ledger[key] = check_routes(pins,tape,key,plan)
    n = len(positions)
    def expert(donor,stress,frame,policy):
        return replay["results"][f"{donor}/{stress}/frame{frame}/{policy}"]

    # The admission rules are fixed. Rebind final demand and CPU wait, then the
    # paid body using that exact slate and eight-job absolute ring origin.
    def join(key,donor,clock,policy,frame,stress=0):
        arm = expert(donor,stress,frame,policy)[key]
        scenario = body["donors"][donor][clock]
        data_key = "62" if key in ("retain","cursor62") else key
        target = scenario[map_name(key)]["cases"][data_key]
        anchor = scenario["anchored_plus4096"]["cases"]["0"]
        if (arm["minimum_terminal"] < 26377 or sum(r[-1] for r in arm["histogram"]) != 11*n
                or target["router_extra_poll_idle_sum_count"] or target["router_late_jobs"]):
            raise ValueError("change in terminal issue or SD exposure needs full replay")
        prepaid = pins["prices"][donor+"/compact"][data_key]
        cold = [v["count"] for v in prepaid["cold_fills"]]
        lazy_prices = lazy["prices"][donor]["62"]
        if key == "retain":
            cold = [0]*len(cold)
            if lazy_prices["min_router_slack"][clock] <= 0:
                raise ValueError("live early gate did not clear")
        gains, extra, card_bytes = [], [], []
        changes = Counter()
        for i, (base,earned) in enumerate(zip(arm["bare_relative_count"],arm["relative_count"],strict=True)):
            off, on = anchor["rows"][i], target["rows"][i]
            patch,wrap,host = [a-b for a,b in zip(ledger[key]["fees"][i],ledger["0"]["fees"][i],strict=True)]
            body_delta = on[0]-on[4] - (off[0]-off[4]) + wrap
            if key == "retain":
                price = dict(zip(lazy["controller_fields"],lazy_prices["rows"][i],strict=True))
                if (patch,wrap,host) != (price["deep_patch"],price["earned_body_wrap_count"],price["tariff_count"]):
                    raise ValueError("lazy routing fee differs")
                if not stress and price["paired_expert_count"] != patch-base:
                    raise ValueError("lazy expert clock differs from the bare control")
                # The independent .30 comparator uses the same +1024 map for
                # both schedules. Remove its measured wrap before composing.
                if price["paired_body_count_"+clock]:
                    raise ValueError("new SD wait on lazy route")
                sd = price["paired_sd_bytes"]
            else:
                expected,sd = prepaid["per_position_delta"][i]
                if key != "cursor62":
                    if on[4]-off[4] != wrap:
                        raise ValueError("body wrap changed")
                    if not stress and expected != patch+wrap-base:
                        raise ValueError("bare expert cost drift")
            changes.update(expert=earned,patch=-patch,body=-body_delta,host=-host,wrap=-wrap)
            gains.append(earned-patch-body_delta-host)
            extra.append(base-patch-body_delta-host)
            card_bytes.append(-sd)
        if sum(gains) != sum(changes[k] for k in ("expert","patch","body","host")):
            raise ValueError("incomplete position ledger")
        if stress:
            # The sweep scales demand service only. Include the corresponding
            # conservative DAT-only fill sensitivity with all host work fixed.
            cold = [v["count"]+round(v["sectors"]*512*HZ_PER_BYTE*stress/100)
                    for v in prepaid["cold_fills"]] if key!="retain" else cold
        return dict(gain_count=gains,startup=cold,sd_saved_B=mean(card_bytes),
                    net_sd_saved_B=(sum(card_bytes)-sum(
                        v["sectors"]*512 for v in prepaid["cold_fills"] if key!="retain"))/n,
                    no_rdram_ms=mean(extra)*MS,
                    components_ms={k:v*MS/n for k,v in changes.items()},
                    stats=arm["totals"])

    panels = {}
    records = {}
    metrics = dict(positions=n,folds=len(pins["prompt_lengths"]),
                   landed=ledger["retain"]["landings"],unused=ledger["retain"]["unused"],
                   uses=ledger["retain"]["uses"])
    costs = {}
    for donor,clk in product(DONORS,("donor","wide")):
        cohort = donor+"/"+clk
        cases = panels[cohort] = {}
        for key in inputs:
            row = join(key,donor,clk,"exposure8",1)
            cases[key] = dict(**row,**series(positions,row["gain_count"],row["startup"],pins["prompt_lengths"]))
        for metric in ("steady_ms","paid_ms"):
            for k in ("62","63","retain"):
                metrics[f"{donor}_{clk}_{k}_{metric}"] = cases[k][metric]
        diff = [b-a for a,b in zip(cases["62"]["gain_count"],cases["retain"]["gain_count"],strict=True)]
        cases["retention_vs_cold"] = series(positions,diff,[-s for s in cases["62"]["startup"]],
                                            pins["prompt_lengths"])
        phys = physical[cohort]
        control = source["results"][donor][clk]
        basis = control["band/base"]["policies"]["none"]
        previous = control["proxy/base"]["policies"]["none"]
        delta_common = basis["ordinary_count"]-previous["ordinary_count"]
        if delta_common != basis["mean_count"]-previous["mean_count"]:
            raise ValueError("non-common baseline adjustment")
        costs[cohort] = dict(common_host_count=delta_common,
                             mix_shift_ms=phys["aligned_correction_vs_previous_ms"],
                             aligned_same_clock_ms=phys["aligned_body_saving_ms"])
        for mirror in ("P0","P1"):
            # Wide is a disjoint-display transfer sensitivity. Use that exposure
            # cohort and head mirror. Retain the primary boot case separately.
            frame,variant = (1,"boot1") if clk=="donor" else (0,"wide_rate")
            plans = records[cohort+"/"+mirror] = {}
            for policy in PLANS:
                calendar = baseline[donor+"/"+mirror]["plans"][policy][variant]
                arms = plans[policy] = {}
                if not isclose(calendar["expert_ms"],expert(donor,0,frame,policy)["0"]["before_head_gain_ms"],
                               abs_tol=1e-8):
                    raise ValueError("unmatched head and expert clock")
                for key in ("0","62","63","retain"):
                    row = join(key,donor,clk,policy,frame)
                    total = sum(row["gain_count"])-sum(row["startup"])
                    cache = calendar["head_and_expert"]["mean_ms"]
                    saving = cache + phys["aligned_body_saving_ms"] + total*MS/n
                    arms[key] = dict(extra_vs_aligned_ms=total*MS/n,head_and_expert_ms=cache,
                                     improved_vs_ordinary_ms=saving,
                                     conditional_elapsed_ms=calendar["ordinary_elapsed_ms"] +
                                         delta_common*MS+phys["aligned_correction_vs_previous_ms"]-saving,
                                     r_dram=row["stats"])
            metrics[f"{donor}_{clk}_{mirror}_exposure8_retain_ms"] = plans["exposure8"]["retain"]["improved_vs_ordinary_ms"]
    # Keep demand-rate sensitivity separate from the main candidate.
    stress_ms = {}
    for d,rate,plan in product(DONORS,(0,10,20),("exposure4","exposure8")):
        sample = stress_ms[f"{d}/{rate}/{plan}"] = {}
        for k in ("62","63","retain"):
            row = join(k,d,"donor",plan,1,rate)
            sample[k] = (sum(row["gain_count"])-sum(row["startup"]))*MS/n
    result = dict(positions=positions,unit="positive means saved vs the same policy on anchored +4096, cap zero",
                  comparison="integrated arms reference ordinary split-source without caching on their own clock",
                  controls=costs,maps=maps,ownership=ledger,panels=panels,integrated=records,
                  demand_stress_ms=stress_ms,prefix_fields=["n","mean_ms","min_ms","max_ms"])
    return result,metrics


HZ_PER_BYTE = 46875/23027


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("wide",type=Path)
    parser.add_argument("iteration",type=Path)
    args = parser.parse_args()
    output = args.wide/"prefix"
    output.mkdir(exist_ok=True)
    score,metrics = calculate(args.wide,args.iteration)
    for file,content in [("score.json",score),("tracking-metrics.json",metrics)]:
        (output/file).write_text(json.dumps(content,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps(metrics,sort_keys=True))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.33
