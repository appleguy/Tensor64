"""Frozen-prior Broad64 expert calendars, in native Count units."""
from collections import Counter
from dataclasses import asdict, dataclass
from . import v6_packed_replay as p
from . import v6_consumer_pack as pack
from .v6_consumer_hook import PricedClock
from .v6_schedule import BANDS, LAYERS, SECTOR, TOP


def prepare(data, training, scored, *, expected_positions=2683):
    """Fit exactly once on prior prompts; build independent prompt lifetimes."""
    if len(training) != 7 or len(scored) != 64:
        raise ValueError("expected seven training and 64 evaluation prompts")
    if expected_positions is not None and sum(len(seq)-1 for seq in scored.values()) != expected_positions:
        raise ValueError("unexpected decode cohort")
    if any(seq[0].n_input + len(seq) > 128 for seq in scored.values()):
        raise ValueError("128 total positions exceeded")
    predictor = p.depth.Tables(list(training.values()), data['weights'])
    prompts = list(scored.values())
    positions = [[fold, step, [[list(keys), [0]*4, 0] for keys in item.layers]]
                 for fold, seq in enumerate(prompts)
                 for step, item in enumerate(seq[1:], 1)]
    tapes = {str(cap): p.selection(prompts, data['weights'], cap, predictor=predictor)
             for cap in (62, 213)}
    return positions, tapes


@dataclass(frozen=True)
class NativeArm:
    name: str
    cap: int
    width: int = 111
    mode: str = "native"

    def slots(self):
        return pack.slots(self.name)[1]


NATIVE_ARMS = {name: NativeArm(name, cap)
               for name, cap in (("aligned62", 62), ("stable213", 213))}


def shapes(down):
    name = {288: "dn4", 420: "dn6"}[down]
    return ("gate4",)*8 + ("up4",)*8 + (name,)*12


class NativeClock(PricedClock):
    def __init__(self, base, entries):
        super().__init__(base, tuple(round(x["idle"]) for x in entries),
                         tuple(round(x["work_delta"]) for x in entries),
                         tuple(x["bytes"] for x in entries))
        self.matched_carries = self.unmatched_carries = self.paired_work_delta = 0

    def carry(self, band, size):
        if size == self.matched[band]:
            self.matched_carries += 1
            self.paired_work_delta += self.delta[band]
        else:
            self.unmatched_carries += 1
        return super().carry(band, size)


def bank_prices(clocks, variant, *, signed=None):
    """Select Q6 down clocks independently of the V6B Q4 reference."""
    if variant not in ("single", "dual-q4", "signed-s", "signed-d"):
        raise ValueError("unknown V6C component clock")
    selected = {kind: variants["d" if variant == "dual-q4" and kind != "dn6" else "s"]
                for kind, variants in clocks.items()}
    if variant.startswith("signed-"):
        if signed is None:
            raise ValueError("signed Q6 clocks are required")
        entry = signed["dn6"][variant[-1]]
        if entry["bytes"] != 26880:
            raise ValueError("signed Q6 clock must match the 64×512 packet")
        selected["dn6"] = entry
    entries = {down: tuple(selected[k] for k in shapes(down)*TOP) for down in (288, 420)}

    def price(base, down):
        return NativeClock(base, entries[down])
    return price


def native_sources(kinds):
    edges = pack.expert_directory(kinds)
    return [{"layer": layer, "bases_by_key": edges[layer*24:(layer+1)*24]}
            for layer in range(LAYERS)]


def native_trace(result, detail, down, source, keys, depths, cursor, early, owners, *, release="logical"):
    """Translate solver brackets into a layer-local absolute Count calendar."""
    count, _, terminal = result
    demand_base = cursor+len(early)
    bound=pack.bind_staging(owners,release)
    starts, releases = pack.release_plan(down, 111, depths, release=bound)
    demand = []
    posts = []
    for (band, sent, n, head, ack, start, end), release in zip(detail["posts"], releases, strict=True):
        rank = release.rank
        posts.append(dict(band=band, tail_before=demand_base+sent, tail_after=demand_base+sent+n,
                          head=demand_base+head, predecessor_ack_bytes=ack, issue=start, published=end,
                          release=dict(release._asdict(), claims=[asdict(c) for c in release.claims])))
        for j, claim in enumerate(release.claims, sent):
            finish = detail["raw"][j]
            demand.append(dict(rank=rank, key=keys[rank], head=demand_base+j+1,
                               file_sector=source["bases_by_key"][keys[rank]]+claim.offset//SECTOR,
                               sectors=claim.size//SECTOR, cart=claim.address, published=end,
                               service=[finish-detail["demand_dat"][j],finish],
                               visible=finish+detail["visibility"]))
    events = []
    prep = []
    transfers = []
    pi = iter(detail["pi"])
    at = 0
    previous_end = 0
    names = shapes(down)
    for kind, args, gap, cost in detail["timeline"]:
        at += gap
        if gap:
            events.append(dict(kind="unattributed_host", start=at-gap, end=at))
        if kind.startswith("prep_"):
            prep.append(dict(kind=kind.removeprefix("prep_"), rank=args[0], start=at, end=at+cost))
            at += cost
            continue
        if kind in ("sync", "carry", "activation_pi", "input_pi", "row_pi"):
            piece = next(pi)
            first = piece["band"]
            rank, local = divmod(first,BANDS)
            origin = piece["cart"]
            size = piece["size"]
            hot = owners[rank]
            hot_end = pack.demand_edges(down,111,len(hot),rank,bound)[0][0]*SECTOR
            weight_offset = pack.offsets(down)[local]+piece["dest"]
            port = dict(piece, rank=rank, key=keys[rank], cart_owner="prefix" if weight_offset < hot_end else "scratch",
                        file_sector=source["bases_by_key"][keys[rank]]+weight_offset//SECTOR,
                        file_byte_offset=source["bases_by_key"][keys[rank]]*SECTOR+weight_offset,
                        ram_base=None, head=demand_base+piece["head"], required_head=demand_base+piece["need"])
            if kind == "carry":
                consumed, _, to_len, lead, work = args
                port["wire"] = [at+to_len, piece["finish"]]
                events.append(dict(kind="consume", band=consumed, shape=names[consumed%BANDS],
                                   start=at+lead, end=at+lead+work))
            elif kind in ("activation_pi", "input_pi"):
                prep_rank, to_len, lead, active, join = args
                active_start = at+lead
                active_end = active_start+active
                join_start = at+cost-join
                prep.append(dict(kind="normalized" if kind=="input_pi" else "down_activation", rank=prep_rank,
                                 start=active_start, end=active_end))
                port.update(wire=[at+to_len, piece["finish"]],
                            activation=[active_start, active_end],
                            issue_span=[at, active_start], join_span=[join_start, at+cost])
                for phase, start, end in (("pi_issue", at, active_start),
                                          ("pi_wait", active_end, join_start),
                                          ("pi_join", join_start, at+cost)):
                    if start < end:
                        events.append(dict(kind=phase, args=(first,piece["part"]), start=start, end=end))
            elif kind == "row_pi":
                consumed, to_len, lead, first_work, probe, tail, join, high, hit = args
                work_start = at+lead
                sample = work_start+first_work
                work_end = sample+probe+tail
                join_start = at+cost-join
                port.update(wire=[at+to_len,piece["finish"]], issue_span=[at,work_start],
                            join_span=[join_start,at+cost])
                if high:
                    port.update(probe=[sample,sample+probe], probe_idle=hit)
                for phase, start, end in (("pi_issue",at,work_start),
                                          ("consume",work_start,sample),
                                          ("pi_probe",sample,sample+probe),
                                          ("consume",sample+probe,work_end),
                                          ("pi_wait",work_end,join_start),
                                          ("pi_join",join_start,at+cost)):
                    if start < end:
                        key = (consumed,names[consumed%BANDS]) if phase == "consume" else (first,piece["part"])
                        events.append(dict(kind=phase,args=key,start=start,end=end))
            else:
                port["wire"] = None
                port["service_envelope"] = [at,piece["joined"]]
            if origin is None or size <= 0 or piece["issue"] < previous_end or piece["issue"] != at:
                raise ValueError("unsorted native PI trace")
            previous_end = piece["joined"]
            transfers.append(port)
            if kind in ("activation_pi", "input_pi", "row_pi"):
                at += cost
                continue
        elif kind == "consume":
            args = (args[0], names[args[0]%BANDS])
        event = dict(kind=kind, args=args, start=at, end=at+cost)
        if kind == "read_gate":
            event.update(required_head=demand_base+args[0], clock="read_consume")
        events.append(event)
        at += cost
    if at != count or next(pi, None) is not None or demand[-1]["head"] != demand_base+starts[-1]:
        raise ValueError("native event trace does not close")
    result = dict(count=count, terminal_window=terminal, keys=keys, depths=depths,
                first_early=cursor, first_demand=demand_base, early_jobs=early,
                prefix_owners=owners, demand_jobs=demand, publications=posts,
                head_reads=[dict(start=a,end=b,head=demand_base+h) for a,b,h in detail["reads"]],
                wait_groups=detail["wait_groups"], pi=transfers, events=events)
    if detail.get("prep_enabled"):
        shares = {k: detail["stats"].get(k, 0) for k in p.TERMS}
        for span in prep:
            cost = span["end"]-span["start"]
            term = "prep_"+span["kind"]
            shares[term] = shares.get(term, 0)+cost
            shares["host_gap"] -= cost
        if shares["host_gap"] < 0 or sum(shares.values()) != count:
            raise ValueError("native prep trace does not close")
        result.update(prep=prep, timing=dict(total=count, shares=shares))
    return result


def calculate(data, positions, tapes, prompt_names, name, donor, *, consumer=None,
              native=False, trace=False, release="logical"):
    """Return per-layer expert clock and traffic; no body, cache or prefill."""
    p.STATE = data
    arm = (NATIVE_ARMS if native else p.ARMS)[name]
    tape = tapes[str(arm.cap)]
    kinds = p.audit.cs.kinds(data)
    sources = native_sources(kinds) if native else data['sources']
    refs, admissions = p.ownership(arm, tape, positions, sources, native=native)

    def runner(detail=False):
        return p.engine(donor, 0, arm.width, 'long', arm.mode, -1 if native else 'center',
                        None if native else 'inline0', consumer=consumer, detail=detail,
                        native=native, release=release)

    run = runner()
    run_trace = runner(detail=True) if trace else None
    requirements = [max(data['limits'][donor+'/'+c]['required'][i] for c in ('wide','donor'))
                    for i in range(LAYERS)]
    rows=[]
    trace_layers=[]
    sums=Counter()
    for j, ((seq, fees), (fold, step, layers)) in enumerate(zip(refs, tape['rows'], strict=True)):
        patch, wraps, tariff = fees
        calculated = [0, 0, 0]
        for layer, ((owners,jobs), (keys, depths, cursor, slate)) in enumerate(zip(seq, layers, strict=True)):
            d=tuple(depths)
            phase=p.splits(d)[(cursor+8)%64]
            total, components, terminal = run(kinds[layer],d,phase,0,(0,0,0,0),
                                              p.clock_equivalent(owners,arm.width),0,0)
            fields=dict(zip(p.TERMS+p.EXTRA+(p.NATIVE_TERMS if native else ()),components,strict=True))
            arrivals=tape['early_landing'][j][layer]
            page_checks=sum(page==0 for _,page in slate)
            fee=16*page_checks+128*len(arrivals)+(192 if step==1 and layer==0 else 0)
            deep=p.PATCH*sum(page>=2 for _,page in slate)
            wrap=p.WRAP*(cursor%64+8>64)
            calculated[0]+=deep; calculated[1]+=wrap; calculated[2]+=fee
            requirement=requirements[layer+1] if layer+1<LAYERS else None
            rows.append(dict(id=prompt_names[fold],step=step,layer=layer,keys=keys,depths=depths,
                early_slate=slate,cursor=cursor,early_jobs=jobs,owners=owners,
                expert_count=total+deep+fee,body_wrap_count=wrap,
                terminal_window=terminal,terminal_required=requirement,
                terminal_eligible=(terminal>=requirement if requirement is not None else False),
                combine_count=22500,components=fields,controller_count=deep+fee,
                admitted=[dict(slot=x[0],key=x[1],required_head=x[3],full_head=x[4]) for x in arrivals]))
            if release != "logical":
                rows[-1]["demand_sector_edges"] = [
                    pack.demand_edges(kinds[layer],arm.width,depth,rank,release)[0]
                    for rank,depth in enumerate(d)]
            sums.update(fields); sums.update(expert_count=total+deep+fee,body_wrap_count=wrap)
            if run_trace is not None and prompt_names[fold] == "b01" and step == 1:
                *resolved, detail = run_trace(kinds[layer],d,phase,0,(0,0,0,0),owners,0,0)
                if tuple(resolved) != (total, components, terminal):
                    raise ValueError("actual and canonical owner timing differ")
                trace_layers.append(dict(layer=layer, controller_count=deep+fee, body_wrap_count=wrap,
                    **native_trace(resolved,detail,kinds[layer],sources[layer],keys,d,cursor,jobs,owners,
                                   release=release)))
        if tuple(calculated)!=(patch,wraps,tariff):
            raise ValueError('per-layer controller fee does not sum')
    result = dict(arm=name,donor=donor,rows=rows,totals=dict(sums),admissions=admissions)
    if run_trace is not None:
        if len(trace_layers) != LAYERS:
            raise ValueError("missing b01 trace layers")
        result["trace"] = trace_layers
    return result
