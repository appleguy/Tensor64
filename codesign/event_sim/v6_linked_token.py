"""Compose the c128 Wo, range expert and packet-head clocks at legal joins."""
import json
from functools import cache
from dataclasses import replace
from itertools import accumulate
from math import ceil
from statistics import mean

from . import v6_event_trial as trial
from . import v6_token_timeline as timeline
from . import v6_window as window
from . import v6_lease_routes as leases
from . import v6_prefix_depth as depth
from .v6_trace import read_trace
from .q8_packet_head import BYTES
from .v6_schedule import MS, BANDS, K144, PAGE, Service, summarize


def head_replay(case, resident, cached_cost=256, *, row_bytes=816, debit=0, cached_ids=None):
    """Replay a preceding-consumer launch milestone and a joined-band fence."""
    first_resident = len(case["bands"])-resident
    if not 0 <= resident <= len(case["bands"]):
        raise ValueError("resident head suffix outside projection")
    if cached_ids is not None:
        cached_ids = frozenset(cached_ids)
        if cached_ids - {band["band"] for band in case["bands"]}:
            raise ValueError("cached head band outside projection")
    end = compute_start = last_join = 0
    old_end = old_start = old_join = 0
    previous_cached = False
    slot_end = {}
    events = []
    for band in case["bands"]:
        i = band["band"]
        old_gate = max(old_end, band["parts"][-1]["join_hi"])
        cached = i >= first_resident if cached_ids is None else i in cached_ids
        if not cached:
            for j, p in enumerate(band["parts"]):
                old_fence = max(old_join, old_start) if not j else old_join
                # First launches can precede the preceding compute start.
                # Anchor to the last transfer in that case.
                fence = max(last_join, compute_start) if not j and p["launch_lo"] >= old_start else last_join
                if not j and p["launch_lo"] < old_start:
                    old_fence = old_join
                launch = fence + p["launch_lo"] - old_fence
                if cached_ids is not None and not j and previous_cached:
                    launch = max(launch, compute_start)
                launch = max(launch, slot_end.get(band["slot"], 0))
                if launch < last_join:
                    raise ValueError("packet PI reservation overlap")
                payload = ceil(p["bytes"]*row_bytes/816)
                trim = min(p["join_hi"]-p["join_lo"], round((p["bytes"]-payload)/(51500*MS)))
                join = launch + p["join_hi"] - p["launch_lo"] - trim
                events.append(dict(kind="head_pi", band=i, part=p["part"], start=launch,
                                   end=join, bytes=p["bytes"], wire_bytes=payload,
                                   cart=0x100000+i*BYTES+p["offset"], slot=band["slot"],
                                   clock="packet length-to-joined reservation"))
                old_join, last_join = p["join_hi"], join
        else:
            events.append(dict(kind="head_resident", band=i, start=end, end=end+cached_cost,
                               bytes=128*row_bytes, clock="fixed cache handoff sensitivity"))
            old_join = band["parts"][-1]["join_hi"]
        ready = end+cached_cost if cached else max(end,last_join)
        compute_start = ready + band["compute_lo"] - old_gate
        end = compute_start + band["compute"] + debit
        events.append(dict(kind="head_consumer", band=i, start=compute_start, end=end,
                           clock="measured aggregate consumer duration"))
        old_start, old_end = band["compute_lo"], band["compute_hi"]
        if not cached:
            slot_end[band["slot"]] = end
        previous_cached = cached
    sweep = end+case["total"]-old_end
    fee = sum(case[k]["total"] for k in ("kernel","activation","global"))+case["global"]["gap"]
    return dict(count=sweep+fee, sweep=sweep, events=events)


def body_source(layer, pi, endpoints, visibility):
    old = window.attention(layer, pi)
    starts = {name:parts[0][0] for name,parts in window.fragments(layer)}
    return dict(origin=0, control_end=old["count"], actors=old["actors"],
                transfers=[dict(p, cart=p["address"], bytes=p["size"],
                                start=p["lo"], end=p["hi"], wire_start=p["wire"],
                                wire_end=p["done"], join_start=p["join_lo"],
                                rdram_slot_offset=p["address"]-starts[p["name"].rsplit(".",1)[0]])
                           for p in old["transfers"]],
                sd=[(a,b,b+visibility) for a,b in zip((0,*endpoints),endpoints)])



def compact_early(endpoints, pages, layer):
    credit = 0
    out = []
    for a,b,page in zip(endpoints,(0,*endpoints[:7]),pages,strict=True):
        sectors = media_sectors(page*PAGE,PAGE,layer)
        credit += min(a-b-1,round((PAGE-sectors)*512/(23027*MS)))
        out.append(a-credit)
    return out


def body_window(service, plan, w, endpoints, stress, *, detailed=False):
    """Price the ordinary router-gated poll, with no PI-idle probes in body."""
    busy = dict(cpu=[], pi=[(p["issue"][0],p["join"][1]) for p in plan["transfers"]])
    if detailed:
        return window.window(service,dict(count=plan["end"],busy=busy,
                             transfers=[dict(hi=p["join"][1]) for p in plan["transfers"]]),
                             len(endpoints),stress,endpoints=endpoints)
    delay, multiplier, pressure = window.STRESS[stress]
    slip = ceil(delay/MS)
    raw = slip+ceil(endpoints[-1]*(1+multiplier))
    last = raw+service.visibility
    idle = service.poll+window.IDLE_COUNT
    drain = ceil(max(0,last-plan["end"]-service.poll//2)/idle)
    overlap = sum(max(0,min(b,raw)-max(a,slip)) for a,b in busy["pi"])
    return plan["end"]+w["post"]+service.poll+drain*idle+ceil(overlap*pressure)

def attention_transport(pi, i, layer):
    """Use the same logical PI pieces and per-role packed slopes in every replay."""
    if layer is None:
        return pi
    rates = {}
    for key, parts in window.fragments(i):
        name, row, _ = key.split(".")
        row = int(row)
        role = "o" if name == "out" else "q" if row < 768 else "k" if row < 1024 else "v"
        rates.update({a: pi["slope"]*layer[role]/816 for a, _ in parts})
    return dict(pi, wire_rates=rates)


def attention_prices(data, body_replay, variants, mixed=None, compound=True):
    prices = {}
    for donor in data["services"]:
        service = Service(**donor)
        name = service.name
        pi = data["transport"][name]
        original = data["media"]["r"][name]["8"]
        for i in range(12):
            archive = window.attention(i, pi)
            endpoints, transport = original, pi
            if mixed is not None:
                layer = mixed[i]
                transport = attention_transport(pi, i, layer)
                if compound:
                    payload = mean(media_sectors(i*256,256,layer)*512 for i in range(4))
                    credit = round((131072-payload)/(23027*MS))
                    endpoints = [t-min(credit*j,t-1) for j,t in enumerate(original,1)]
            source = body_source(i, transport, endpoints, service.visibility)
            for wo, issue in variants:
                plan = body_replay(source, extra=wo, host=True, early=issue=="av_entry",
                                   checkpoint=284 if issue=="av_entry" else 0)
                if mixed is not None:
                    for p in plan["transfers"]:
                        matrix,row,_ = p["name"].split(".",2)
                        role = "o" if matrix=="out" else "q" if int(row)<768 else "k" if int(row)<1024 else "v"
                        p["wire_bytes"] = ceil(p["bytes"]*mixed[i][role]/816)
                busy = dict(cpu=[], pi=[(p["issue"][0],p["join"][1]) for p in plan["transfers"]])
                body = dict(count=plan["end"], busy=busy,
                            transfers=[dict(hi=p["join"][1]) for p in plan["transfers"]])
                # The ordinary HEAD read waits for both the body and PI. CPU
                # busy is not needed for the optional checkpoints (disabled).
                for stress in window.TICKS:
                    w = window.window(service, body, len(endpoints), stress, endpoints=endpoints)
                    prices[name,i,wo,issue,stress] = plan,w
            # The older archive uses the non-CPU-exclusive body for its
            # additive accounting. Remove it once before placing either arm.
            prices[name,i,"archive"] = window.window(
                service, archive, len(original), "nominal", endpoints=original)["count"]
    return prices


def layout(manifest):
    tensors = manifest["files"]["Q4_K_M"]["tensors"]
    roles = dict(q="attn_q",k="attn_k",v="attn_v",o="attn_output",
                 gate="ffn_gate_exps",up="ffn_up_exps",down="ffn_down_exps")
    return [dict({k:tensors[f"blk.{i}.{v}.weight"]["row_bytes"] for k,v in roles.items()},v=816)
            for i in range(12)]


def packed_at(offset, layer):
    gate_bytes = 16*52224
    before = min(offset,gate_bytes)
    after = max(0,offset-gate_bytes)
    return ceil(before*(layer["gate"]+layer["up"])/1632 +
                after*layer["down"]/544)


def media_sectors(start, length, layer):
    return ceil((packed_at((start+length)*512,layer)-packed_at(start*512,layer))/512)



def memory(head_bands, extra, mixed):
    band = 128*(630 if mixed else 816)
    persistent = head_bands
    if head_bands in (36,44,45):
        persistent -= 6
    if head_bands in (46,47):
        persistent -= 8
    temporary = head_bands-persistent
    head_bytes = persistent*band
    # The reader also owns one boundary sector. Its alignment in a new
    # image is not known, so publish both nominal and page-aligned fits.
    base = 3*2**20
    prompt = 699360
    aligned_prompt = 692224
    guard = 512 if persistent else 0
    work = extra*53248
    lease = temporary*band + (512 if temporary else 0)
    remain = base-head_bytes-guard
    from_prompt = work if remain<work else 0
    return dict(persistent_bands=persistent,reclaim_bands=temporary,
                persistent_bytes=head_bytes+guard, prompt_bytes=lease+from_prompt,
                persistent_wo_bytes=work-from_prompt, prompt_wo_bytes=from_prompt,
                nominal_fits=remain>=0 and lease+from_prompt<=prompt,
                aligned_fits=ceil(head_bytes/4096)*4096+guard+work-from_prompt<=base
                             and lease+from_prompt<=aligned_prompt,
                first_fill_bytes=head_bytes, lazy_fill_bytes=temporary*band,
                serial_pi_floor_ms=head_bytes/51500,
                lazy_pi_floor_ms=temporary*band/51500,
                in_order_fill_already_reads_payload=True)

def expert_model(service, clock, d, layer, slow=False, compact_sd=True, tile_debit=0):
    if layer is None:
        return service,clock,None
    dat = list(service.dat)
    for r,depth in enumerate(d):
        for j, (start,n) in enumerate(zip(accumulate(K144,initial=0),K144)):
            if j >= 10-depth:
                break
            k = 10*r+j
            compact = media_sectors(depth*PAGE+start,n,layer)
            if compact_sd:
                dat[k] = max(1,dat[k]-round((n-compact)*512/(23027*MS)))
    def wire(band, offset, size):
        return 2*ceil((packed_at(offset*512+size,layer)-packed_at(offset*512,layer))/2)
    if slow or tile_debit:
        tiles_up = 12*(int(layer["gate"]==432)+int(layer["up"]==432))
        tiles_down = 16*int(layer["down"]==288)
        fees = [round(t*.05) if slow else tile_debit*(tiles_up if i%BANDS<16 else tiles_down)
                for i,t in enumerate(clock.consume)]
        clock = replace(clock,consume=tuple(t+f for t,f in zip(clock.consume,fees,strict=True)),
                        intercepts=tuple(t+f for t,f in zip(clock.intercepts,fees,strict=True)))
    return replace(service,dat=tuple(dat)),clock,wire



def route_plan(prompts, weights):
    """Fit each held prompt's static pins and causal slate on other prompts."""
    routes, details = [], []
    for fold, prompt in enumerate(prompts):
        tables = leases.fit(prompts,fold,weights)
        pins = [[] for _ in range(12)]
        warm = [[0]*24 for _ in range(12)]
        for slot,(layer,key) in enumerate(tables.programs.order[:69]):
            key //= 2
            pins[layer].append((key,depth.SLOTS[slot]))
            warm[layer][key] = 1
        cursor = 0
        for step,(order,item) in enumerate(zip(tables.causal(prompt),prompt[1:],strict=True),1):
            plan = depth.plan(order,warm,item.layers,4,detail=True)
            row = [fold,step]
            layers = []
            for i,d in enumerate(plan["codes"]):
                first = cursor
                cursor += 8
                row.append([*d,cursor%64])
                cursor += 40-sum(d)
                layers.append(dict(layer=i,keys=item.layers[i],depths=d,first_early=first,tail=cursor,
                                   pins=pins[i],slate=plan["actions"][i]))
            routes.append(row)
            details.append(dict(layers=layers,prefill=prompt[0].n_input,token=item.input_id,
                                output=item.next_id,depth_fee=depth.extra(plan,4),
                                prompt_start=step==1))
    return routes,details


def substitute_trace(archived, layers, masks):
    """Use the recorded fixed envelopes with new causal identities and ring."""
    witness = trace_inputs(archived)
    actual = []
    for old,row in zip(witness,layers,strict=True):
        i,keys = row["layer"],row["keys"]
        first = row["first_early"]
        e = dict(next(p for p in old if p["kind"]=="early_publish"))
        owned = [e]
        for key,cart in row["pins"]:
            owned.append(dict(kind="pin_lease",key=key,cart=cart))
        for j,(k,p) in enumerate(row["slate"]):
            owned.append(dict(kind="sd_job_envelope",job=first+j,key=k,page=p,
                              rank=keys.index(k) if k in keys else None,useful=k in keys,
                              sectors=PAGE,cart=depth.SLOTS[69+j],
                              file_sector=timeline.sector(i,k,p*PAGE)))
        actual.append(owned)
        row["mask"] = masks[trial.index(tuple(row["depths"]))]
    return actual

def observations(root, *, with_routes=False):
    """Read the donor clocks once, for local and in-memory replays alike."""
    read = json.loads
    data = trial.inputs(root)
    fixed = timeline.discovery.inputs(root)
    console = root/"console-cycle-20261227"
    table = read((console/"search/event-cost/schedule.json").read_bytes())
    saved = read((console/"token/sim/timeline.json").read_bytes())
    head = read((root/"projection-issue-20261227/full/fixed/measured/comparison.json").read_bytes())
    weights = leases.inputs(root)["weights"] if with_routes else None
    return dict(data=data, fixed=fixed, table=table, saved=saved, head=head, weights=weights)


def simulate(root, body_replay, *, cached_cost=256, mixed=None, slow=False, paired_positions=None, prompts=None, detail=True, compact_sd=True, tile_debit=0, inputs=None):
    """A supplied observation bundle can be reused without changing its routes."""
    raw = observations(root,with_routes=prompts is not None) if inputs is None else inputs
    data = dict(raw["data"])
    fixed,table,saved,head = (raw[k] for k in ("fixed","table","saved","head"))
    source = [case for case in head["cases"] if case["mode"]=="p" and case["ok"]]
    variants = ((0,"av_exit"),(1,"av_exit"),(2,"av_exit"),(1,"av_entry"),(2,"av_entry"))
    resident_counts = (0,16,24,30,36,38,39,44,45,46,47) if mixed else (0,16,24,30,36)
    heads = {(n,k):head_replay(c,n,cached_cost,row_bytes=630 if mixed else 816,
                               debit=5000 if slow else 0)
             for k,c in enumerate(source) for n in resident_counts}
    prep = head["vector_prep"]["total"]
    if mixed is None:
        assert all(heads[0,k]["sweep"]==c["total"] for k,c in enumerate(source))
    cases = [(wo,issue,n) for wo,issue in variants for n in resident_counts
             if memory(n,wo,mixed)["nominal_fits"]]
    bodies = attention_prices(fixed,body_replay,variants,mixed,compact_sd)
    clock = trial.fit(data["ledger"]["range"],continuous=True)
    services = [trial.idle.prices(d,"phase")[0] for d in data["donors"]]
    retuned = saved["runs"]["retuned"]
    orig_head = sum(c for k,c in retuned["wall_terms"].items() if k.startswith("head_"))
    index = next(i for i,r in enumerate(data["routes"]) if r[:2]==
                 [saved["capture"]["fold_index"],saved["capture"]["step_one_based"]])
    original_index = index
    old_routes = data["routes"]
    source_index = {tuple(r[:2]):j for j,r in enumerate(old_routes)}
    archived_lengths = [0]*7
    for fold,step,*_ in old_routes:
        archived_lengths[fold] = max(archived_lengths[fold],step)
    details = None
    if prompts is not None:
        data["routes"],details = route_plan(prompts,raw["weights"])
        index = next(j for j,r in enumerate(data["routes"]) if r[:2]==[2, min(90,len(prompts[2])-1)])
    results, traces = {}, {}
    keep = [j for j,r in enumerate(data["routes"])
            if paired_positions is None or tuple(r[:2]) in paired_positions]
    for service in services:
        name = service.name
        if clock.count_per_byte != table["coefficient"]["range_"+name]:
            raise ValueError("range clock differs from frozen masks")

        @cache
        def demand(d,split,layer):
            spec = trial.task(d,table["masks"][trial.index(d)],"range",split)
            sd, host, wire = expert_model(service,clock,d,mixed[layer] if mixed else None,slow,compact_sd,tile_debit)
            return trial.simulate(sd, **spec, timing=host, fast_idle=True, transport=wire)

        rows = trial.idle.states(data)
        fixed_costs = [
            a+b-orig_head-sum(bodies[name,i,"archive"] for i in range(12))
            for a,b in zip(data["outside"][name],data["half"][name],strict=True)]
        if details is not None:
            # Force a common host envelope at equal prompt position. Free
            # trajectories beyond the archive use the last same-prompt donor.
            original_costs = fixed_costs
            fixed_costs = []
            for j,(fold,step,*_) in enumerate(data["routes"]):
                k = original_index if j==index else source_index[fold,min(step,archived_lengths[fold])]
                old_wrap = sum(len(window.ring_cuts(c[4]-8,8))-1 for c in old_routes[k][2:])
                new_wrap = sum(len(window.ring_cuts(c[4]-8,8))-1 for c in data["routes"][j][2:])
                fixed_costs.append(original_costs[k]+350*(new_wrap-old_wrap))
        routes = [sum(demand(d,split,i)["ticks"]+256 for i,(d,split) in enumerate(row)) for row in rows]
        early_service = next(Service(**s) for s in fixed["services"] if s["name"]==name)
        endpoints = fixed["media"]["r"][name]["8"]
        witness = trace_inputs(retuned)
        actual = retuned["layers"]
        if details is not None:
            actual = details[index]["layers"]
            witness = substitute_trace(retuned,actual,table["masks"])
        for stress in window.TICKS:
            ranking = {}
            body_totals = {}
            for wo,issue in variants:
                base = [bodies[name,i,wo,issue,stress] for i in range(12)]
                if details and mixed and compact_sd:
                    @cache
                    def elapsed(i,pages):
                        return body_window(early_service,*base[i],
                                           compact_early(endpoints,pages,mixed[i]),stress)
                    body_totals[wo,issue] = [
                        sum(elapsed(i,tuple(p for _,p in layer["slate"]))
                            for i,layer in enumerate(z["layers"])) for z in details]
                else:
                    body_totals[wo,issue] = [sum(w["count"] for _,w in base)]*len(routes)
            for wo,issue,n in cases:
                id = f"wo{wo}_{issue}_head{n}"
                for mirror in range(len(source)):
                    selected_head = heads[n,mirror]
                    wall = [(r+f+body+prep+selected_head["count"])*MS
                            for r,f,body in zip(routes,fixed_costs,body_totals[wo,issue],strict=True)]
                    key = f"{id}_p{mirror}"
                    ranking[key] = dict(memory=memory(n,wo,mixed),token_ms=summarize([wall[j] for j in keep]), witness_ms=wall[index],
                                        paired_ms=summarize([ranking[f"wo0_av_exit_head0_p{mirror}"]["positions_ms"][j]-wall[j]
                                                             for j in keep])
                                        if wo or n else summarize([0]*len(keep)),
                                        positions_ms=wall)
                    if detail and name=="resident1" and stress=="nominal" and mirror==0 and issue=="av_exit" and wo<2 and n in (0,36):
                        traces[key] = compose(witness, retuned, actual, bodies, wo, issue, stress, service,
                                              clock, selected_head, prep, fixed_costs[index],mixed,slow,compact_sd,tile_debit,
                                              early_service,endpoints if details and mixed and compact_sd else None)
                        if details:
                            traces[key]["events"][-1]["id"] = details[index]["output"]
                        if abs(traces[key]["wall"]*MS-wall[index])>1e-6:
                            raise ValueError("linked witness differs from route price")
            results[name,stress] = ranking
    return dict(results={f"{a}/{b}":v for (a,b),v in results.items()}, traces=traces,
                positions=[row[:2] for row in data["routes"]],
                capture=(dict(fold_index=data["routes"][index][0],step_one_based=data["routes"][index][1],
                              input_id=details[index]["token"],next_id=details[index]["output"])
                         if details else saved["capture"]),
                route_details=details,
                intervals="Half-open absolute Count from token input, PI through join, original logical ACK sectors",
                sizing=dict(stage_payload=52224, head_band=128*(630 if mixed else 816),
                            recovered=3*2**20, expired_prompt=699360))


def trace_inputs(run):
    kinds = {"sd_job_envelope", "pin_lease", "early_publish"}
    return [[e for e in run["events"] if e.get("layer")==i and e["kind"] in kinds]
            for i in range(12)]


def compose(witness, archived, actual, bodies, wo, issue, stress, service, clock, head, prep, fixed, mixed, slow, compact_sd, tile_debit, early_service, endpoints):
    trace = timeline.Trace()
    for e in archived["events"]:
        if e["start"]>=archived["layers"][0]["start"]:
            break
        if e.get("additive"):
            trace.charge(e["kind"],e["end"]-e["start"],model="saved_fixed_host")
    layers = []
    charged = trace.now
    for original, route, owned in zip(archived["layers"],actual,witness,strict=True):
        i = original["layer"]
        first = route["first_early"]
        keys = route["keys"]
        d = tuple(route["depths"])
        start = trace.now
        oldpost, = [e for e in owned if e["kind"]=="early_publish"]
        before = oldpost["start"]-original["start"]
        trace.charge("pre_publish_host",before,layer=i,model="saved_fixed_host")
        plan,w = bodies[service.name,i,wo,issue,stress]
        if endpoints is not None:
            w = body_window(early_service,plan,w,compact_early(
                endpoints,tuple(p for _,p in route["slate"]),mixed[i]),stress,detailed=True)
        post_len = w["post"]+350*(len(window.ring_cuts(first,8))-1)
        trace.charge("early_publish",post_len,layer=i,head=first,tail=first+8)
        origin = trace.now
        hot = [{} for _ in keys]
        for e in owned:
            if e["kind"]=="pin_lease" and e["key"] in keys:
                hot[keys.index(e["key"])][0] = e["cart"]
        early = [e for e in owned if e["kind"]=="sd_job_envelope"]
        prior = 0
        for e,job in zip(early,w["jobs"],strict=True):
            j = e["job"]
            trace.event("sd_job_envelope",origin+prior,origin+job["raw"],job=j,layer=i,
                        visible_by=origin+job["visible"],key=e["key"],page=e["page"],
                        cart=e["cart"],file_sector=e["file_sector"],sectors=e["sectors"])
            prior = job["raw"]
            if e["useful"]:
                hot[e["rank"]][e["page"]] = e["cart"]
        if tuple(len(h) for h in hot)!=d:
            raise ValueError("permanent and early source ownership changed")
        trace.charge("body",plan["end"],layer=i,model="aggregate_body_DAG")
        for p in plan["transfers"]:
            trace.event("pi",origin+p["issue"][0],origin+p["join"][1],layer=i,
                        wire_start=origin+p["wire"][0],wire_end=origin+p["wire"][1],
                        hold_until=origin+p["hold_until"],slot=p["slot"],cart=p["cart"],
                        bytes=p["bytes"],wire_bytes=p.get("wire_bytes",p["bytes"]))
        for k, (lo,hi) in plan["actors"].items():
            trace.event("body_actor",origin+lo,origin+hi,layer=i,name=k)
        early_poll = w["count"]-plan["end"]-w["post"]-w["drain"]
        head_last = first
        for n in range(w["polls"]):
            if n:
                trace.charge("early_idle",window.IDLE_COUNT,layer=i)
            head_now = first+sum(origin+j["visible"]<=trace.now+early_poll//2 for j in w["jobs"])
            trace.charge("early_head",early_poll,layer=i,head=head_now,head_before=head_last,tail=first+8)
            head_last = head_now
        if head_last != first+8:
            raise ValueError("early list failed to drain")
        match = sum(e["end"]-e["start"] for e in archived["events"] if
                    e.get("layer")==i and e.get("additive") and e["kind"] in
                    ("match_remap","depth_adapter_fee") and e["start"]>=oldpost["end"])
        trace.charge("post_read_host",match+256,layer=i,model="saved_match_and_pi_table")
        combine = next(e["end"]-e["start"] for e in archived["events"]
                       if e.get("layer")==i and e["kind"]=="layer_combine")
        charged += before+post_len-w["post"]+match+combine
        sd, host, wire = expert_model(service,clock,d,mixed[i] if mixed else None,slow,compact_sd,tile_debit)
        tail,demand = timeline.demand(trace,i,keys,d,first+8,route["mask"],hot,sd,host,transport=wire)
        if tail!=route["tail"]:
            raise ValueError("route altered ring cursor")
        trace.charge("layer_combine",combine,layer=i,model="saved_host_envelope")
        layers.append(dict(layer=i,start=start,end=trace.now,first_early=first,tail=tail,
                           keys=keys,depths=d,demand_count=demand["ticks"],
                           waits=demand["stats"].get("idle_wait",0),posts=demand["posts"]))
    final = fixed-charged
    if final<0:
        raise ValueError("negative residual after linking archived host")
    trace.charge("remaining_fixed_host_envelope",final)
    trace.charge("head_vector_prep",prep)
    origin = trace.now
    trace.charge("packet_head",head["count"])
    for p in head["events"]:
        row = dict(p)
        kind,a,b = (row.pop(k) for k in ("kind","start","end"))
        trace.event("pi" if kind=="head_pi" else kind,origin+a,origin+b,**row)
    trace.event("recorded_output",trace.now,trace.now)
    result = dict(wall=trace.now, wall_terms=dict(trace.wall), layers=layers,
                  events=sorted(trace.events,key=lambda e:e["start"]))
    timeline.validate(result)
    return result
