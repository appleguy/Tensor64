"""Sector-packed T1 tails and swappable prefix leases on native forecast tapes."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
from typing import NamedTuple

from .t1_causal import NATIVE_ZHASH, PI, SD
from .t1_traffic import LAYERS, MIB, PAGE, SECTOR, calc, layout, model_geometry, pad

HEAD = 25e-6
SETUP = 100e-6


class Pool:
    """Fixed tail slots; the first-page binding can be exchanged on admission."""
    def __init__(self, slots):
        self.empty = list(slots)
        self.live = {}
        self.visits = Counter()

    def choose(self, key, protected):
        if key in self.live:
            return self.live[key]
        if self.empty:
            return self.empty.pop()
        eligible = [k for k in self.live if k not in protected]
        if eligible:
            victim = min(eligible, key=self.visits.__getitem__)
            if self.visits[key] > self.visits[victim]:
                return self.live.pop(victim)
        return None


def placement(mib, fixed, sizes):
    sizes = sorted(set(sizes))
    base = pad(fixed, PAGE)
    # Three forecast prefixes, four independently live bypass prefixes and tails.
    forecast = list(range(base, base+3*PAGE, PAGE))
    bypass = [(base+(3+i)*PAGE, base+7*PAGE+i*(max(sizes)-PAGE)) for i in range(4)]
    cursor = bypass[-1][1] + max(sizes)-PAGE
    unit = sum(sizes)
    groups = (mib*MIB-cursor)//unit
    prefix_base = pad(cursor, PAGE)
    while prefix_base + groups*unit > mib*MIB:
        groups -= 1
    if groups < 1:
        raise ValueError("budget cannot hold both pools")
    counts = {size: groups for size in sizes}
    remainder = mib*MIB-prefix_base-groups*unit
    for size in reversed(sizes):
        if remainder >= size:
            counts[size] += 1
            remainder -= size
    prefix = prefix_base
    tail = prefix_base + sum(counts.values())*PAGE
    pools = {}
    for size in sizes:
        pools[size] = []
        for _ in range(counts[size]):
            pools[size].append((prefix, tail))
            prefix += PAGE
            tail += size-PAGE
    return dict(pools=pools, forecast=forecast, bypass=bypass, end=tail,
                slack_B=mib*MIB-tail, fixed_B=fixed, controls_alignment_B=prefix_base-cursor+base-fixed,
                reserve_B=cursor-base, slots_by_size=counts,
                regions=dict(fixed=[0,fixed], forecast=[base,base+3*PAGE],
                             bypass_prefix=[base+3*PAGE,base+7*PAGE],
                             bypass_tail=[base+7*PAGE,cursor],
                             permanent_prefix=[prefix_base,prefix],
                             permanent_tail=[prefix,tail]))


def transfers(blocks, prefix, tail):
    """Count 128 KiB source seam cuts after splitting the page-table extent."""
    logical = 0
    fragments = 0
    for block in blocks:
        for start in range(0,block.rows,block.tile):
            left = min(block.tile,block.rows-start)*block.row
            while left:
                if logical < PAGE:
                    address = prefix + logical
                    owner = PAGE-logical
                else:
                    address = tail + logical-PAGE
                    owner = left
                count = min(left, owner, PAGE-address%PAGE)
                left -= count
                logical += count
                fragments += 1
    return fragments


def grant_prefixes(posted, observed_head):
    """Bind the observed prefix of a local FIFO; keep later pages in flight."""
    if not 0 <= observed_head <= len(posted):
        raise ValueError("HEAD outside posted forecast group")
    return dict(posted[:observed_head]), posted[observed_head:]


class Lease(NamedTuple):
    key: tuple
    prefix: int
    tail: int
    ready_B: int  # Hit, returned forecast prefix, or no data at wave entry.


def serve(pool, counts, speculative, free, bypass, blocks, size, *, leases=None):
    """Return costs for at most four live readers with no relocation."""
    if len(counts)>4:
        raise ValueError("a demand wave may hold at most four expert leases")
    out = Counter()
    out["issued_B"] = len(speculative)*PAGE
    out["forecast_grants"] = len(speculative)
    protected = set(counts)
    loan = iter(bypass)
    for key,n in counts.items():
        pool.visits[key] += n
        target = pool.choose(key,protected)
        early = speculative.pop(key,None)
        if leases is not None:
            ready = size if key in pool.live else (PAGE if early is not None else 0)
        if key in pool.live:
            prefix,tail = target
            out["hits"] += 1
            if early is not None:
                free.append(early)
        else:
            resident = target is not None
            prefix,tail = target if resident else next(loan)
            if early is not None:
                if resident:
                    free.append(prefix)
                prefix = early
                out["useful_B"] += PAGE
            amount = size-PAGE if early is not None else size
            out["demand_B"] += amount
            out["demand_jobs"] += (amount+PAGE-1)//PAGE
            if resident:
                pool.live[key] = prefix,tail
            else:
                out["bypass"] += 1
                if early is not None:
                    free.append(early)
        if leases is not None:
            leases.append(Lease(key,prefix,tail,ready))
        out["pi_fragments"] += transfers(blocks,prefix,tail)
    free.extend(speculative.values())
    if len(free) != 3 or len(set(free)) != 3:
        raise ValueError("forecast lease leak")
    out["unused_B"] = out["issued_B"]-out["useful_B"]
    return out


def rdram_budget(model, ref):
    """Prospective disjoint arena above an explicitly unlinked runtime budget."""
    terms = dict(kv=ref["fp16_kv_B"], head=ref["retained_head_B"],
                 tile_outputs=4*32*768*4, activations=4*32*768*4+2*32*256*4,
                 tokenizer=512*1024, pi_landings=2*PAGE,
                 controller=64*1024, stack=64*1024)
    if 128*model.head.row > PAGE:
        raise ValueError("head band does not fit the PI landing")
    end = 8*MIB
    regions = {}
    for name, size in reversed(list(terms.items())):
        boundary = (end-size)//PAGE*PAGE if name == "pi_landings" else end-size
        regions[name] = [boundary,boundary+size]
        end = boundary
    return dict(regions=regions, runtime_budget_B=end,
                alignment_B=8*MIB-end-sum(terms.values()), bytes=terms)


def replay(tape, forecast, mib, mirrored=False, enable=True, kind="mixed", observe=None,
           *, observe_wave=None, pool_factory=Pool, forecast_limit=3):
    if forecast_limit not in (1,2,3):
        raise ValueError("forecast limit must fit the three leased pages")
    m = layout(kind)
    ref = model_geometry(m,mib,3)
    mirror = ref["retained_head_B"]
    sizes = ref["expert_media_B_by_layer"]
    fixed_bytes = ref["fixed_media_B"]-(0 if mirrored else mirror)
    geo = placement(mib,pad(fixed_bytes,SECTOR),sizes)
    out = defaultdict(Counter)
    for case,pred in zip(tape["cases"],forecast["cases"],strict=True):
        p,a,r = (case[k] for k in ("prompt","predictions","routes"))
        f = pred["forecasts"]
        if case["case"] != pred["case"] or len(f) != len(a)-1:
            raise ValueError("position binding mismatch")
        fixed = calc(p,a,r,m,ref,cache_policy="frequent-rows",final_row_only=True)
        pools = {size: pool_factory(slots) for size,slots in geo["pools"].items()}
        free = list(geo["forecast"])
        for label,stage in fixed.items():
            phase,idx = label.split(":")
            i = int(idx)
            slab = r[i:min(i+32,len(p))] if phase=="prefill" else r[len(p)+i-1:len(p)+i]
            counters = Counter(positions=int(phase=="later" or i==0))
            expert_floor = 0.0
            fixed_pi = sum(stage[k]["pi_B"] for k in ("embedding","attention","router_norm","head"))
            for layer,size in enumerate(sizes):
                pool = pools[size]
                body = stage["expert_layers"][layer]
                if not body["expert_accesses"]:
                    continue
                rows = slab[-1:] if layer==LAYERS-1 and (phase=="later" or i+len(slab)==len(p)) else slab
                count = Counter((layer,k) for row in rows for k in row[layer])
                if len(count)!=body["expert_accesses"]:
                    raise ValueError("native expert PI access set changed")
                blocks = m.expert(layer)
                wave_floor = 0.0
                for start in range(0,len(count),4):
                    wave = dict(list(count.items())[start:start+4])
                    posted = []
                    paid = 0.0
                    if phase=="later" and enable:
                        window = sum(b.payload for b in m.attention)/PI
                        paid = SETUP
                        for k in f[i-1][layer]:
                            key = layer,k
                            if key not in pool.live:
                                if (len(posted)>=forecast_limit or not free or
                                        (len(posted)+1)*(PAGE/SD+HEAD)+SETUP > window):
                                    break
                                posted.append((key,free.pop()))
                        paid += HEAD*len(posted)
                    # This fixed donor arm observes the full modeled group at its
                    # PI-idle boundary. Only a returned ordinal grants ownership.
                    spec, pending = grant_prefixes(posted,len(posted))
                    if pending:
                        raise ValueError("forecast completion assumption violated")
                    leases = [] if observe_wave is not None else None
                    cost = serve(pool,wave,spec,free,geo["bypass"],blocks,size,leases=leases)
                    if observe_wave is not None:
                        observe_wave(leases,blocks,cost,pools,free)
                    counters.update(cost)
                    wire = len(wave)*size/PI
                    media = cost["demand_B"]/SD
                    # Serial HEAD allowance per command, then charge any cuts above one per tile.
                    grants = cost["demand_jobs"]*HEAD
                    cuts = (cost["pi_fragments"]-len(wave)*sum(b.tiles for b in blocks))*HEAD
                    wave_floor += max(wire,media)+paid+grants+cuts
                    counters["setup_s"] += SETUP if phase=="later" and enable else 0
                    counters["forecast_grant_s"] += HEAD*cost["forecast_grants"]
                    counters["demand_grant_s"] += grants
                    counters["grant_s"] += paid+grants
                    counters["seam_s"] += cuts
                expert_floor += wave_floor
            counters["pi_B"] = fixed_pi+stage["experts"]["pi_B"]
            counters["sd_B"] = counters["issued_B"]+counters["demand_B"]
            counters["floor_s"] = fixed_pi/PI+expert_floor
            head = stage["head"]["pi_B"]/PI
            counters["head_serial_s"] = max((counters["pi_B"]/PI)-head,counters["sd_B"]/SD)+head
            if observe is not None:
                observe(case["case"],case["stop"],label,counters)
            for group in ("all",case["stop"]):
                out[group,phase].update(counters)
    return dict(kind=kind,geometry={k:v for k,v in geo.items() if k not in ("pools","bypass","forecast")},
                rdram=rdram_budget(m,ref),
                startup=dict(sd_B=ref["fixed_media_B"],pi_B=mirror,
                             retained_suffix_in_shared_sector_B=pad(fixed_bytes,SECTOR)-fixed_bytes,
                             cart_temporary_alias=None if mirrored else
                             [geo["regions"]["forecast"][0],
                              geo["regions"]["forecast"][0]+pad(mirror,SECTOR)]),
                cohorts={group:{phase:out[group,phase] for phase in ("prefill","later")}
                         for group in ("all","lf","cap")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--volume",action="store_true",help="compare compact tied formats against packed mixed")
    parser.add_argument("--positions",type=Path,help="write a gzip JSON per-position ledger for --volume")
    args = parser.parse_args()
    tape,forecast = (json.loads(sys.stdin.readline()) for _ in range(2))
    if forecast["native_zhash"]!=NATIVE_ZHASH or len(tape["cases"])!=64:
        raise ValueError("incorrect T1 tape")
    scenarios = {}
    positions = {}
    for mib in (48,56):
        if args.volume:
            for kind in ("mixed","q4","q4-head"):
                name = f"{mib}-{kind}"
                rows = []
                def record(case,stop,position,counters):
                    rows.append(dict(case=case,stop=stop,position=position,**counters))
                scenarios[name]=replay(tape,forecast,mib,kind=kind,
                                       observe=record if args.positions else None)
                if args.positions:
                    positions[name] = rows
        else:
            for mode in ("mirror","packed","packed-no-forecast"):
                scenarios[f"{mib}-{mode}"]=replay(tape,forecast,mib,mirrored=mode=="mirror",
                                                  enable=mode!="packed-no-forecast")
    metrics = {}
    for name,arm in scenarios.items():
        for group,phases in arm["cohorts"].items():
            if phases["later"]["positions"]<=0:
                raise ValueError("missing cohort")
            for phase,row in phases.items():
                for field in ("floor_s","head_serial_s","sd_B","pi_B","unused_B","setup_s",
                              "forecast_grant_s","demand_grant_s","seam_s"):
                    metrics[f"{name}_{group}_{phase}_{field}".replace("-","_")] = row[field]/row["positions"]
                if phase == "later":
                    row["causal_budget_s_per_position"] = 1.2-row["floor_s"]/row["positions"]
                    row["head_serial_budget_s_per_position"] = 1.2-row["head_serial_s"]/row["positions"]
    args.output.write_text(json.dumps(dict(scenarios=scenarios,metrics=metrics),indent=2)+"\n")
    if args.positions:
        with gzip.open(args.positions,"wt") as file:
            json.dump(positions,file,separators=(",",":"))


if __name__ == "__main__":
    main()
