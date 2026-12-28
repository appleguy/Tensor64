"""Explain one saved c128 position without changing the archived score."""
import argparse

from collections import Counter
from itertools import accumulate
import json
from pathlib import Path
from statistics import mean
import sys

from . import v6_discovery as discovery
from . import v6_event_trial as trial, v6_lease_routes as leases
from . import v6_prefix_depth as depth, v6_window as window
from .pi_cuts import pi_cuts
from .q8_head_overlap import BAND_BYTES as HEAD_BAND, tuned_pi_count
from .tinybrain_v6 import WIDTH, dense_embedding_pi
from .v6_pi_lookahead import geometry
from .v6_schedule import BANDS, BUNDLE, K144, LAYERS, PAGE, PI_PAGE_BYTES, SECTOR, Service, TICK_HZ
from .v6_search_adapter import Model
from .v6_prefetch_table import LOOKUP, MATCH, PATCH, SAVE
from .v6_trace import read_trace


def phase(rows, fold, step):
    """Absolute descriptor number in this prompt's replay, starting at zero."""
    tail = 0
    position = 0
    for f, j, *layers in rows:
        if f != fold:
            continue
        position += 1
        if position != j or len(layers) != LAYERS:
            raise ValueError("discontinuous replay")
        starts = []
        for a, b, c, d, saved in layers:
            starts.append(tail)
            if (tail+8) % 64 != saved:
                raise ValueError("saved ring phase mismatch")
            tail += 48-a-b-c-d
        if j == step:
            return starts, tail
    raise ValueError("position not found")


def extract(stream, spec):
    """Rebuild only this position's choices, using causal history in memory."""
    fold, step = spec["fold"], spec["step"]
    arms, _ = read_trace(stream)
    prompts = list(arms[8, "free"].values())
    seq = prompts[fold][:step+1]
    if len(seq) != step+1 or seq[-1].n_input != 1:
        raise ValueError("need one recorded generation position")
    tables = leases.fit(prompts, fold, spec["weights"])
    order = next(row for j, row in enumerate(tables.causal(seq), 1) if j == step)
    pins = [[] for _ in range(LAYERS)]
    for slot, (i, code) in enumerate(tables.programs.order[:69]):
        if code % 2:
            raise ValueError("permanent pages must be page zero")
        pins[i].append([code//2, depth.SLOTS[slot]])
    if [sum(1 << key for key, _ in row) for row in pins] != spec["pins"]:
        raise ValueError("pin fit differs from archived fold")
    warm = [[int(k in dict(row)) for k in range(24)] for row in pins]
    current = seq[-1]
    plan = depth.plan(order, warm, current.layers, 4, detail=True)
    prompts[fold] = seq
    inherited = Model(prompts, (), {}).fold(fold, tuple(spec["pins"]))["steps"][-1]
    return dict(fold=fold, step=step, input_id=current.input_id, next_id=current.next_id,
                previous_next_id=seq[-2].next_id, pins=pins, keys=current.layers,
                depths=plan["codes"], slates=plan["actions"], lookup=inherited["lookup"]["table128"],
                match_extra=[x["extra"]["table128"] for x in inherited["layers"]],
                depth_fee=depth.extra(plan, 4))


def sector(layer, key, offset=0):
    """Dense logical pack of all 288 bundles, independent of FAT/LBA."""
    return (layer*24+key)*BUNDLE+offset


class Trace:
    def __init__(self):
        self.now = 0
        self.events = []
        self.wall = Counter()

    def event(self, kind, start, end, **fields):
        if not 0 <= start <= end:
            raise ValueError("invalid interval")
        self.events.append(dict(kind=kind, start=start, end=end, **fields))

    def charge(self, kind, ticks, **fields):
        self.event(kind, self.now, self.now+ticks, additive=True, **fields)
        self.wall[kind] += ticks
        self.now += ticks


def early(t, i, first, slate, routes, pins, transport, service, endpoints, extra):
    info = dict(layer=i, model="fixed8_body")
    t.charge("chooser", LOOKUP+8*PATCH+extra, **info)
    t.charge("depth_adapter_fee", sum(page>=2 for _,page in slate)*PATCH, **info)
    cuts = window.ring_cuts(first, 8)
    t.charge("early_publish", service.post[0]+350*(len(cuts)-1), head=first, tail=first+8,
             ring_cuts=cuts, **info)
    origin = t.now
    body = window.attention(i, transport)
    w = window.window(service, body, 8, "nominal", endpoints=endpoints)
    hot = [{0: pins[k]} if k in pins else {} for k in routes]
    for j, ((key, page), job) in enumerate(zip(slate, w["jobs"], strict=True)):
        cart = depth.SLOTS[69+j]
        use = key in routes
        if use:
            hot[routes.index(key)][page] = cart
        done = origin+job["raw"]
        start = origin if j == 0 else origin+w["jobs"][j-1]["raw"]
        t.event("sd_job_envelope", start, done, job=first+j, ring_slot=(first+j)%64,
                key=key, page=page, weight_sector=page*PAGE, cart=cart, file_sector=sector(i,key,page*PAGE), sectors=PAGE,
                rank=routes.index(key) if use else None, slot=j, useful=use,
                start_basis="TAIL_or_prior_endpoint", visible_by=origin+job["visible"], **info)
    t.charge("body", body["count"], **info)
    for name, (a, b) in body["actors"].items():
        t.event("body_actor", origin+a, origin+b, name=name, **info)
    for resource, spans in body["busy"].items():
        for a, b in spans:
            t.event("body_occupancy", origin+a, origin+b, resource=resource, **info)
    for p in body["transfers"]:
        band,offset = divmod(p["address"]-window.ATTENTION,window.BAND)
        t.event("pi", origin+p["lo"], origin+p["hi"], name=p["name"], cart=p["address"],
                bytes=p["size"], rdram=None,slot=band%2,rdram_slot_offset=offset,
                wire_start=origin+p["wire"],
                wire_end=origin+p["done"], join_start=origin+p["join_lo"], **info)
    prev = first
    for r in range(w["polls"]):
        if r:
            t.charge("early_idle", window.IDLE_COUNT, **info)
        observed = first + sum(origin+j["visible"] <= t.now+service.poll//2 for j in w["jobs"])
        t.charge("early_head", service.poll, head_before=prev, head=observed,
                 tail=first+8, sample=t.now+service.poll//2, **info)
        prev = observed
    if prev != first+8 or t.now-origin != w["count"]-service.post[0]:
        raise ValueError("early drain does not close")
    for j, (key, page) in enumerate(slate):
        if key not in routes:
            t.event("temp_release", t.now,t.now,slot=j,cart=depth.SLOTS[69+j],
                    reason="unused_after_full_HEAD_and_router", **info)
    t.charge("match_remap", 8*PATCH+4*MATCH, **info)
    t.charge("depth_adapter_fee", 16*4, **info)
    return hot


def _wait_polls(run, keys, first, base):
    """Per idle read, from explicit solver groups. Count includes token origin."""
    for wait in run["wait_groups"]:
        band, need = wait["band"], wait["need"]
        rank, local = divmod(band, BANDS)
        reads = run["reads"][wait["first_read"]:wait["stop_read"]]
        release, end, observed = reads[-1]
        if observed < need:
            raise ValueError("waiting band never observed its fence")
        for attempt, (a, b, head) in enumerate(reads, 1):
            sample = a+(b-a)//2
            released = head >= need
            if released != (sample >= wait["visible_by"]) or released != (attempt == len(reads)):
                raise ValueError("inconsistent HEAD visibility or retry group")
            yield dict(rank=rank, key=keys[rank], band=band, local_band=local,
                       job=first+need-1, head_required=first+need,
                       raw_end=base+wait["raw_end"], visible_by=base+wait["visible_by"],
                       sample=base+sample, poll_end=base+b, head=first+head,
                       attempt=attempt, attempts=len(reads), released=released,
                       release_sample=base+release+(end-release)//2, release_end=base+end)


def demand(t, i, keys, depths, first, mask, hot, service, clock, *, transport=None):
    base = t.now
    parent = dict(layer=i, model="range_host")
    spec = trial.task(depths, mask, "range", trial.idle.phase_cuts(depths)[first%64])
    spec["placement"] = trial.place(depths, depths, 10, guard="range", hot=[
        [(x-depth.SCRATCH)//PI_PAGE_BYTES for _, x in sorted(row.items())] for row in hot])
    run = trial.simulate(service, **spec, timing=clock, detail=True, transport=transport)
    placed = spec["placement"]
    starts, bands = geometry(depths,None)
    ends = list(accumulate(K144, initial=0))
    reads = iter(run["reads"])
    waits = _wait_polls(run, keys, first, base)
    transfers = iter(run["pi"])
    posts = iter(zip(run["posts"], placed.releases, strict=True))
    ready = first
    sent = first
    raw_index = 0
    last_raw = None
    pieces = []
    for kind, key, gap, cost in run["timeline"]:
        if kind == "idle":
            wait = next(waits)
            if gap:
                t.charge("demand_idle", gap, before=kind, head_before=ready, tail=sent,
                         **wait, **parent)
        elif gap:
            t.charge("host_gap", gap, before=kind, **parent)
        lo, hi = t.now, t.now+cost
        if kind == "post":
            (band, cursor, count, head, ack, a, b), release = next(posts)
            if (lo,hi,sent,ready) != (base+a,base+b,first+cursor,first+head):
                raise ValueError("publication cursor mismatch")
            r = release.rank
            cuts = window.ring_cuts(sent,count)
            t.charge("demand_publish",cost,band=band,rank=r,head=ready,tail=sent+count,
                     ring_cuts=cuts,head_required=first+release.head,ack_previous=ack,
                     fences=release.fence, **parent)
            for j in range(release.first,release.first+count):
                k = 10*r+j
                start = max(hi,last_raw+service.gaps[k]) if last_raw is not None else hi
                end = base+run["raw"][raw_index]
                if end-start != service.dat[k]:
                    raise ValueError("media endpoints differ")
                offset = depths[r]*PAGE+ends[j]
                t.event("sd_service",start,end,job=sent,ring_slot=sent%64,rank=r,key=keys[r],
                        cart=placed.address(r,offset),file_sector=sector(i,keys[r],offset),
                        sectors=K144[j],weight_sector=offset,visible_by=end+service.visibility,**parent)
                last_raw = end
                raw_index += 1
                sent += 1
        elif kind == "idle" or kind.startswith("read_"):
            a,b,h = next(reads)
            if (lo,hi)!=(base+a,base+b):
                raise ValueError("read clock mismatch")
            if kind == "idle" and (ready >= wait["head_required"] or
                    (lo+cost//2,hi,first+h) != (wait["sample"],wait["poll_end"],wait["head"])):
                raise ValueError("idle read does not match the solver wait")
            t.charge("demand_head", cost, reason=kind,head_before=ready,head=first+h,tail=sent,
                     sample=lo+cost//2, **parent)
            ready = first+h
        elif kind in ("carry","sync"):
            p = next(transfers)
            r, local = divmod(p["band"], BANDS)
            offset = bands[p["band"]][1][p["part"]][3]
            if (lo,hi,ready)!=(base+p["issue"],base+p["joined"],first+p["head"]):
                raise ValueError("PI clock mismatch")
            pieces.append((r,offset,p["size"]//SECTOR,hi))
            t.charge("carried_pi_and_consumer" if kind=="carry" else "sync_pi",cost,**parent)
            t.event("pi",lo,hi,rank=r,key=keys[r],band=p["band"],local_band=local,
                    part=p["part"],slot=p["slot"], cart=p["cart"],bytes=p["size"],
                    weight_sector=offset,file_sector=sector(i,keys[r],offset), rdram=None,
                    rdram_slot_offset=p["dest"], wire_start=lo+(key[2] if kind=="carry" else 0),
                    wire_end=base+p["finish"],head=ready,head_required=first+p["need"],
                    ack_sectors=p["ack"],overlap=p["overlap"],
                    **({"wire_bytes":p["wire_bytes"]} if transport is not None else {}),**parent)
            t.event("ack",hi,hi,rank=r,sectors=p["ack"],band=p["band"],part=p["part"],**parent)
            if kind == "carry":
                consumer(t,key[0],keys,lo+key[3],lo+key[3]+key[4],parent)
        elif kind == "consume":
            t.charge("expert_work",cost,**parent)
            consumer(t,key[0],keys,lo,hi,parent)
        elif kind == "gate":
            t.charge("expert_gate",cost,rank=key[0],name="SiLU(gate) * up",**parent)
        elif kind != "end" or cost:
            raise ValueError(f"unknown event {kind}")
    if next(waits, None) is not None:
        raise ValueError("unused solver wait")
    if t.now-base != run["ticks"] or sent!=ready or sent!=first+starts[-1]:
        raise ValueError("demand tail did not drain")
    for r, row in enumerate(hot):
        for page, cart in row.items():
            if cart not in depth.SLOTS[69:]:
                continue
            release = max(end for rank, off, n, end in pieces
                          if rank == r and off < (page+1)*PAGE and off+n > page*PAGE)
            t.event("temp_release",release,release,rank=r,key=keys[r],page=page,cart=cart,
                    slot=depth.SLOTS[69:].index(cart),reason="last_fragment_joined",**parent)
    return sent, run


def consumer(t, band, keys, lo, hi, parent):
    rank, local = divmod(band,BANDS)
    t.event("expert_consumer",lo,hi,rank=rank,key=keys[rank],band=band,local_band=local,
            name="gate_and_up" if local<16 else "down_projection",slot=band%2,**parent)


def head(t, receipt):
    """Transplant the two adjusted component receipts on the .313 mean clock."""
    a,b = [case for case in receipt["cases"] if case["mode"]=="adjusted" and case["ok"]]
    source = dict(model="adjusted_head_receipt_mean")
    t.charge("head_vector_prep", receipt["vector_prep"]["total"], **source)
    for component in ("kernel", "activation"):
        t.charge("head_"+component, mean(c[component]["total"] for c in (a,b)), **source)
    origin = t.now
    t.charge("head_sweep",mean(c["total"] for c in (a,b)),**source)
    for l,r in zip(a["bands"],b["bands"],strict=True):
        band = l["band"]
        if band != r["band"]:
            raise ValueError("different head geometry")
        t.event("head_consumer",origin+mean((l["compute_lo"],r["compute_lo"])),
                origin+mean((l["compute_hi"],r["compute_hi"])), band=band,name="tied_output_projection",
                vocabulary_rows=[128*band,128*(band+1)],**source)
        for p,q in zip(l["parts"],r["parts"],strict=True):
            if any(p[k]!=q[k] for k in ("part","offset","bytes")):
                raise ValueError("different head fragment order")
            def at(key):
                return origin+mean((p[key],q[key]))
            t.event("pi",at("launch_lo"),at("join_hi"),band=band,part=p["part"],
                    cart=depth.LAYOUT["head"][0]+band*HEAD_BAND+p["offset"],
                    bytes=p["bytes"], slot=l["slot"], rdram=None, len_lo=at("len_lo"),
                    launch_hi=at("launch_hi"),join_start=at("join_lo"),**source)
    t.charge("head_merge_gap",mean(c["global"]["gap"] for c in (a,b)),**source)
    t.charge("head_merge",mean(c["global"]["total"] for c in (a,b)),**source)


def embedding(t, token):
    band,row = divmod(token,128)
    base = depth.LAYOUT["head"][0]+band*HEAD_BAND
    for name, offset, size in (("codes",row//8*6144,6144),
                               ("scales",128*WIDTH+row//8*384,384)):
        for addr,n in pi_cuts(base+offset,size,PI_PAGE_BYTES):
            lo = t.now
            t.charge("embedding",tuned_pi_count(n), model="tied_embedding")
            t.event("pi",lo,t.now,cart=addr,bytes=n,rdram=None,name=name,model="tied_embedding")


def build(root, selected):
    directory = "console-cycle-20261227"
    def read(path):
        return json.loads((root/path).read_bytes())
    data = trial.inputs(root)
    fold, step = (selected[k] for k in ("fold","step"))
    row = next(i for i,r in enumerate(data["routes"]) if r[:2]==[fold,step])
    starts, tail = phase(data["routes"],fold,step)
    transport = discovery.inputs(root)
    schedule = read(directory+"/search/event-cost/schedule.json")
    live, permanent = [read(directory+f"/search/leases/landing/{name}.json")[row]
                       for name in ("live","permanent")]
    original = read("resident-history-integration/replay.json")
    fixed = original["layouts"]["full_usb"]["histories"]["static"]["scenarios"]["resident"]["128"]["count"]
    receipt = read("pi-full-resident-measured/comparison.json")
    early_service = Service(**transport["services"][0])
    sd,_ = trial.idle.prices(data["donors"][0],"phase")
    clock = trial.fit(data["ledger"]["range"],continuous=True)
    if clock.count_per_byte != schedule["coefficient"]["range_resident1"]:
        raise ValueError("range calibration differs from frozen score")
    runs = {}
    for name,masks in (("retuned",schedule["masks"]),("old",data["masks"])):
        t = Trace()
        t.event("token_input",0,0,id=selected["input_id"],head=starts[0],tail=starts[0])
        embedding(t, selected["input_id"])
        t.charge("token_lookup",selected["lookup"]-SAVE)
        layers = []
        terms = Counter()
        for i, keys in enumerate(selected["keys"]):
            first = starts[i]
            begin = t.now
            pins = dict(selected["pins"][i])
            hot = early(t,i,first,selected["slates"][i],keys,pins,transport["transport"][sd.name],
                        early_service,transport["media"]["r"][sd.name]["8"],selected["match_extra"][i])
            d = tuple(map(len, hot))
            reconstructed = [4*keys.index(k)+p if k in keys else -1 for k,p in selected["slates"][i]]
            if (list(d)!=list(selected["depths"][i]) or [*d,(first+8)%64]!=data["routes"][row][i+2]
                or reconstructed!=live[i+2] or sum((k in pins)<<r for r,k in enumerate(keys))!=permanent[i+2]
                or any(sorted(p)!=list(range(len(p))) for p in hot)):
                raise ValueError("saved route or page owner mismatch")
            code = trial.index(d)
            mask = masks[code]
            t.charge("pi_table_lookup",256,layer=i,table_code=code,mask=mask)
            demand_start = t.now
            end, run = demand(t,i,keys,d,first+8,mask,hot,sd,clock)
            if end != (starts[i+1] if i+1<LAYERS else tail):
                raise ValueError("layer altered later ring phase")
            terms.update({k:run["stats"].get(k,0) for k in trial.FEATURES})
            t.charge("layer_combine",fixed["combine"]/LAYERS,layer=i,
                     name="accumulate_four_experts_in_routed_order",model="fixed_component")
            layers.append(dict(layer=i,start=begin,end=t.now,keys=keys,depths=d,code=code,mask=mask,
                               first_early=first,first_demand=first+8,tail=end,demand_start=demand_start,
                               demand_count=run["ticks"],carries=run["stats"].get("first",0)+run["stats"].get("high",0),
                               posts=[p[0] for p in run["posts"]],terms={k:run["stats"].get(k,0) for k in trial.FEATURES}))
        t.charge("save_history",SAVE)
        t.charge("final_norm",fixed.get("final_norm",fixed["router"]),model="fixed_component")
        prev = t.now
        head(t,receipt)
        if t.now-prev != fixed["head"]:
            raise ValueError(f"head does not match .313 budget: {t.now-prev} vs {fixed['head']}")
        expected = data["outside"][sd.name][row]+data["half"][sd.name][row]
        outside = t.now-terms.total()-256*LAYERS
        if outside>expected or (t.wall["depth_adapter_fee"]!=selected["depth_fee"]):
            raise ValueError(f"archived outside accounting: {outside} vs {expected}, {t.wall}")
        if outside<expected:
            t.charge("unassigned_fixed_envelope",expected-outside,model="frozen_score_residual")
        t.event("recorded_output",t.now,t.now,id=selected["next_id"],head=tail,tail=tail,
                sampling_count=None)
        releases = {(e["layer"],e["slot"]):e["end"] for e in t.events if e["kind"]=="temp_release"}
        for e in [e for e in t.events if e["kind"]=="sd_job_envelope"]:
            t.event("temp_lease",e["start"],releases[e["layer"],e["slot"]],layer=e["layer"],
                    slot=e["slot"],cart=e["cart"],bytes=PI_PAGE_BYTES,key=e["key"],page=e["page"],
                    useful=e["useful"],start_basis="conservative_envelope")
        for i, row_pins in enumerate(selected["pins"]):
            for key,cart in row_pins:
                t.event("pin_lease",0,t.now,layer=i,key=key,page=0,cart=cart,bytes=PI_PAGE_BYTES,
                        file_sector=sector(i,key),initialized_before_trace=True)
        runs[name] = dict(wall=t.now, wall_terms=dict(t.wall),demand_terms=dict(terms),layers=layers,
                          events=sorted(t.events,key=lambda e:e["start"]))
    return dict(schema=1, clock_hz=TICK_HZ, units="Count", address_units="zero-based byte offsets",
                placement="warm model cart layout and a separate logical 288-bundle file",
                intervals="Half-open [start,end), equal endpoints are milestones. Only additive events sum to wall. PI span is source/destination reservation through join. Wire fields and SD spans are modeled except head receipt brackets.",
                cart_layout=depth.LAYOUT,
                capture=dict(fold_index=fold,step_one_based=step,row_zero_based=row,layer_indexing="zero_based",
                             input_id=selected["input_id"],next_id=selected["next_id"],head_in=starts[0],head_out=tail,
                             positions_before=step-1),
                limits=["Only route and token identities are recorded at this position.",
                        "file_sector is logical packed expert-relative file offset. Physical LBA and actual extent order are unknown.",
                        "RDRAM addresses are not assigned in this token build. PI slot/offset is relative.",
                        "Warm pins exist at entry. No boot fill or additional sampler cost is in the frozen score.",
                        "Early SD envelopes include the transferred .45.9 route calendar gaps. Demand service uses unchanged ordinal resident1 prices. No cross-list contention or new service estimate.",
                        "Head stamps are mean local bounds from the two adjusted .278 synthetic passes, transplanted to the packed head addresses, not absolute cross-clock marker alignment."],
                range_count_per_byte=clock.count_per_byte, outside=expected,runs=runs)


def validate(run):
    """Check the flattening against half-open bus and ownership semantics."""
    events = run["events"]
    now = 0
    for span in (e for e in events if e.get("additive")):
        if span["start"] != now:
            raise ValueError("noncontiguous wall partition")
        now = span["end"]
    if now != run["wall"]:
        raise ValueError("wall partition does not reach the output")
    pi = [e for e in events if e["kind"]=="pi"]
    if any(p["end"]>q["start"] for p,q in zip(pi,pi[1:])):
        raise ValueError("overlapping PI reservations")
    end = iter(pi)
    p = next(end,None)
    for r in (e for e in events if e["kind"] in ("early_head","demand_head","early_publish","demand_publish")):
        while p is not None and p["end"]<=r["start"]:
            p = next(end,None)
        if p is not None and p["start"]<r["end"]:
            raise ValueError("publication or read during PI reservation")
    for layer in run["layers"]:
        i = layer["layer"]
        local = [e for e in events if e.get("layer")==i]
        jobs = [e for e in local if e["kind"] in ("sd_service","sd_job_envelope")]
        if [e["job"] for e in jobs]!=list(range(layer["first_early"],layer["tail"])):
            raise ValueError("lost or reordered SD descriptor")
        tails = [e for e in local if e["kind"] in ("early_publish","demand_publish")]
        if any(e["tail"]-e["head"]>63 for e in tails):
            raise ValueError("ring overflow")
        for rank in range(4):
            cursor = 0
            joined = {}
            parts = sorted((e for e in local if e["kind"]=="pi" and e.get("rank")==rank),
                           key=lambda e:e["end"])
            for e in parts:
                offset = e["weight_sector"]
                if offset < cursor or offset in joined or e["head_required"]>e["head"]:
                    raise ValueError("invalid PI join or HEAD authorization")
                joined[offset] = offset+e["bytes"]//SECTOR
                while cursor in joined:
                    cursor = joined.pop(cursor)
                if cursor!=e["ack_sectors"]:
                    raise ValueError("ACK crossed a hole")
            if cursor!=BUNDLE or joined:
                raise ValueError("incomplete PI coverage")


WAIT_FIELDS = ("head_before", "tail", "rank", "key", "band", "local_band", "job",
               "head_required", "raw_end", "visible_by", "sample", "poll_end", "head",
               "attempt", "attempts", "released", "release_sample", "release_end")


def head_waits(trace, archived):
    """Sidecar for a frozen token. Permit only added demand_idle attributes."""
    # Normalize tuples and numeric object keys without mutating either input.
    original = json.loads(json.dumps(trace, allow_nan=False))
    rows = {}
    for name, run in original["runs"].items():
        rows[name] = []
        jobs = {(e["layer"], e["job"]):e for e in run["events"] if e["kind"] == "sd_service"}
        for e in run["events"]:
            if e["kind"] != "demand_idle":
                continue
            job = jobs[e["layer"], e["job"]]
            if ((job["rank"], job["key"], job["end"], job["visible_by"]) !=
                    (e["rank"], e["key"], e["raw_end"], e["visible_by"])
                    or e["job"]+1 != e["head_required"]):
                raise ValueError("blocking descriptor disagrees with service")
            row = dict(layer=e["layer"], start=e["start"], end=e["end"])
            row.update({k:e.pop(k) for k in WAIT_FIELDS})
            rows[name].append(row)
    if original != archived:
        raise ValueError("replay differs from archive outside demand_idle enrichment")
    return dict(schema=1, clock_hz=trace["clock_hz"], capture=trace["capture"],
                units="Modeled token-relative Count. HEAD is absolute and exclusive.",
                semantics="Join on layer, start, end. Attempts start at 1. A poll samples at its "
                          "midpoint. release_sample is the first successful sample and release_end "
                          "is its host return. No physical bus or CPU timestamps.",
                runs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Image C specialist directory")
    parser.add_argument("selection",type=Path,help="one position exported with extract()")
    parser.add_argument("--head-waits", type=Path, metavar="ARCHIVED_TIMELINE",
                        help="emit only blocked-band metadata after exact replay comparison")
    args = parser.parse_args()
    selected = json.loads(args.selection.read_bytes())
    trace = build(args.evidence,selected)
    for run in trace["runs"].values():
        validate(run)
    if args.head_waits:
        trace = head_waits(trace, json.loads(args.head_waits.read_bytes()))
    json.dump(trace,sys.stdout,separators=(",",":"),allow_nan=False)
    print()


if __name__=="__main__":
    main()

# Author · tensor64-sim · Codex GPT-6.2 Sol · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.3.1
