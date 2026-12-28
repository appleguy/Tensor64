"""Independent bounded V6C consumer-window replay of the saved b01 routes."""
import argparse
from collections import Counter, defaultdict, deque
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from . import v6_early_slates as early
from .v6_gate48_replay import POLICY
from .v6_pi_lookahead import RankBridge

BANDS = 28
PAGE = 0x20000
STEM = "body/value/exact/decode/ordered/qk/stripe/physical/color/idle/train/scheduled"


class InlinePool:
    def __init__(self, workers):
        if workers != 1:
            raise ValueError("only the one-position replay is supported")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def imap_unordered(self, fn, jobs):
        return map(fn, jobs)


def histories(root):
    data, archive = early.inputs(root, "body", 53715, [POLICY], 1, True, panel4=True,
                                 folded=True, decode_value="scheduled", qkv_aligned=True)
    opts = data["decode"]
    clock = early.projection.position.install(opts["projection_clock"], root, "t")
    score = root / STEM / "owned/ordered/concurrent/physical/score.json"
    opts["projection_clock"] = early.projection.v6_layer_window.install(
        clock, json.loads(score.read_text()), "c", "point")

    def one(task):
        label, donor = task
        early.STATE["scored"]["b01"] = early.STATE["scored"]["b01"][:2]
        case, probe = early.configuration(label)
        _, order, fills = early.schedule_parts(label)
        return label, donor, early.visits(case, donor, ["b01"], probe, order, fills)

    with (patch.object(early, "schedule", one),
          patch.object(early.multiprocessing, "get_context", return_value=type("Local", (), {"Pool": InlinePool})),
          archive.open("rb") as stream):
        return early.execute(data, stream)["policies"][POLICY]


def consumer_bands(layer):
    by_band = defaultdict(list)
    for e in layer["events"]:
        if e["kind"] == "consume":
            band = e["band"] if "band" in e else e["args"][0]
            by_band[band].append((e["start"], e["end"]))
    if set(by_band) != set(range(4*BANDS)):
        raise ValueError("missing original consumer")
    return by_band


def observed(layer, at):
    return max((x["head"] for x in layer["head_reads"] if x["end"] <= at),
               default=layer["first_demand"])


def available(layer, band, at, piece):
    # Preserve the exact whole-band observed HEAD check. A cross-rank
    # move uses only a retained prefix, independent of successor scratch.
    return (piece["required_head"] <= observed(layer, at)
            and (band//BANDS == piece["rank"] or piece["cart_owner"] == "prefix"))


def candidates(layer, bands):
    """Single issue at entry to a PI-idle, unsliced terminal down consumer."""
    pieces = layer["pi"]
    possible = {}
    for band in (27, 55, 83):
        target = [p for p in pieces if p["band"] == band+1]
        if len(target) != 2 or any("service_envelope" not in p for p in target):
            continue
        possible[band] = []
        if len(bands[band]) != 1:
            continue
        lo, hi = bands[band][0]
        if any(p["issue"] < hi and lo < p["joined"] for p in pieces):
            continue
        for p in target:
            size, addr = p["size"], p["cart"]
            if (p["slot"] == band%2 or addr%PAGE+size > PAGE
                    or addr%2 or p["dest"]%8 or size%2):
                raise ValueError("wrong split lease or seam")
            if p["cart_owner"] == "prefix" and available(layer, band, lo, p):
                possible[band].append(p)
    return possible


def overlap(span, others):
    lo, hi = span
    return sum(max(0, min(hi, b)-max(lo, a)) for a, b in others)


def flow(capacity, windows, joins):
    """Max divisible wire units admitted to marked consumer windows."""
    source, sink = ("source",), ("sink",)
    edge = defaultdict(dict)

    def arc(u,v,n):
        edge[u][v] = n
        edge[v][u] = 0

    for p, n in enumerate(capacity):
        arc(source, ("piece",p), n)
    for b, budget in windows.items():
        arc(("band",b), sink, budget)
    for p,b in joins:
        arc(("piece",p), ("band",b), capacity[p])
    total = 0
    while True:
        back = {source: None}
        queue = deque([source])
        while queue and sink not in back:
            u = queue.popleft()
            for v, n in edge[u].items():
                if n > 0 and v not in back:
                    back[v] = u
                    queue.append(v)
        if sink not in back:
            return total
        v, path = sink, []
        while back[v] is not None:
            u = back[v]
            path.append((u,v))
            v = u
        n = min(edge[u][v] for u,v in path)
        for u,v in path:
            edge[u][v] -= n
            edge[v][u] += n
        total += n


def wire_bound(layer, bands, horizon):
    """Relax scheduling into divisible wire, keeping entry HEAD and work."""
    windows = {b: sum(z-a for a,z in spans) for b,spans in bands.items()}
    spans = [interval for group in bands.values() for interval in group]
    # Activation-prep carries have their own dependency and no granted
    # permission to move into a normal consumer.
    pieces = [p for p in layer["pi"] if not p.get("activation")]
    service, links, occupied = [], set(), 0
    for j,p in enumerate(pieces):
        if p["wire"] is None:
            service.append(p["joined"]-p["issue"])
        else:
            a,z = p["wire"]
            service.append(z-a)
            occupied += overlap((a,z), spans)
            # A split checkpoint may have started after the original
            # consumer entry. Always include its known original owner.
            for b in range(max(0,p["band"]-2),p["band"]):
                if overlap((a,z),bands[b]):
                    links.add((j,b))
        for b in range(max(0,p["band"]-horizon), p["band"]):
            if available(layer,b,bands[b][0][0],p):
                links.add((j,b))
    ceiling = flow(service,windows,links)
    if ceiling < occupied:
        raise ValueError("original overlap missing from relaxation")
    win = ceiling-occupied
    useful = {j for j,_ in links}
    return dict(horizon=horizon, baseline_overlap=occupied, optimistic_overlap=ceiling,
                additional=win, synchronous_eligible=sum(pieces[j]["wire"] is None for j in useful),
                synchronous_eligible_by_rank=dict(Counter(pieces[j]["rank"] for j in useful
                                                           if pieces[j]["wire"] is None)))


def choose_indivisible(windows):
    """Exact weighted matching for single launches with a two-band horizon."""
    states = {frozenset(): (0, ())}
    for band, options in sorted(windows.items()):
        next_states = {}
        for used, (value, path) in states.items():
            for piece, target, benefit in ((None, band, 0), *options):
                if piece in used:
                    continue
                pending = frozenset({piece}) if target == band+2 else frozenset()
                score = value+benefit
                if pending not in next_states or score > next_states[pending][0]:
                    next_states[pending] = (score, path+((band,piece),))
        states = next_states
    return max(states.values(), key=lambda x:x[0])


def indivisible_bound(layer, bands, horizon, fee):
    """Freeze midpoint and activation carries. Reassign one intact PI piece per window."""
    spans = list(bands.items())
    pieces = layer["pi"]
    fixed_windows, fixed_pieces = set(), set()
    original = defaultdict(list)
    touches = {}
    for j,p in enumerate(pieces):
        if p["wire"] is None:
            continue
        touched = [(b,n) for b,ss in spans if (n:=overlap(p["wire"],ss))]
        touches[j] = touched
        for b,n in touched:
            original[b].append((j,n))
            if p.get("activation") or len(touched)>1 or p["band"] != b+1:
                fixed_windows.add(b)
    for b,ss in spans:
        if len(ss)!=1 or len(original[b])>1:
            fixed_windows.add(b)
    for b in fixed_windows:
        fixed_pieces.update(j for j,_ in original[b])
    windows = {}
    base = sum(n for values in original.values() for _,n in values)
    fixed = sum(n for b in fixed_windows for _,n in original[b])
    for b,ss in sorted(spans):
        windows[b] = []
        if b in fixed_windows:
            continue
        a,z = ss[0]
        for j,p in enumerate(pieces):
            if j in fixed_pieces or not b < p["band"] <= b+horizon:
                continue
            known = dict(touches.get(j,())).get(b)
            if known is not None:
                windows[b].append((j,p["band"],known))
            elif not p.get("activation") and available(layer,b,a,p):
                # Whole-transfer overlap allowance at entry. No gain past
                # the original work envelope and no overlap credited twice.
                wire = p["wire"]
                length = (wire[1]-wire[0]) if wire else (p["joined"]-p["issue"])
                value = max(0,min(z-a,length)-fee)
                if value:
                    windows[b].append((j,p["band"],value))
    value, path = choose_indivisible(windows)
    if value+fixed < base:
        raise ValueError("original carries missing from intact-piece bound")
    moved = []
    for b,j in path:
        was = original[b]
        if j is None or (was and was[0][0]==j):
            continue
        p = pieces[j]
        moved.append(dict(from_band=b, target=p["band"], part=p["part"], size=p["size"],
                          cart=p["cart"], required=p["required_head"], seen=observed(layer,bands[b][0][0]),
                          previous=[(pieces[k]["band"],pieces[k]["part"],pieces[k]["size"]) for k,_ in was]))
    return dict(baseline=base, additional=value+fixed-base, assignments=moved)

def backbone(layer, matches):
    """Serial CPU partition. Nested consumer spans in carry events get one bill."""
    events = [dict(item) for item in layer["events"]]
    for p in layer["prep"]:
        events.append(dict(p,kind="preparation"))
    events.sort(key=lambda e:(e["start"],-e["end"]))
    selected = {}
    selected_ops = {}
    chosen = {(p["band"],p["part"]) for p in matches.values() if p is not None}
    for p in layer["pi"]:
        if (p["band"],p["part"]) in chosen:
            selected_ops[p["issue"]] = p
    at = 0
    for e in events:
        a,z = e["start"],e["end"]
        if e["kind"]=="consume":
            band = e["band"] if "band" in e else e["args"][0]
            if band in matches:
                selected[a] = matches[band]
        if z <= at:
            if a==z:
                continue
            if e["kind"]!="consume":
                raise ValueError("unsupported nested timing event")
            continue
        if a!=at:
            raise ValueError(("gap in original CPU partition",at,e))
        at=z
        yield e, selected.get(a), selected_ops.get(a)
    if at!=layer["count"]:
        raise ValueError("unclosed expert calendar")


def retime(layer, matches, *, branch=256, lead=155, join=507, active=1790, phase=0,
           to_len=63, anchor_posts=True, detail=False):
    """Earliest shadow calendar preserving posts and returned-HEAD floors.

    Leave original SD publication timestamps in place whenever feasible.
    Shift that and all downstream service if pushed later. A retained read
    waits as needed to return at least its original head. Such holds are a
    phase sensitivity for a matched replay, not a runtime oracle.
    """
    posts = iter(layer["publications"])
    reads = iter(layer["head_reads"])
    jobs = {j["head"]:j for j in layer["demand_jobs"]}
    visible = {}
    first = layer["first_demand"]
    sent = seen = first
    now = spill = holds = raw = 0
    chosen = []
    joins = {}
    replayed_reads = []
    ack = [0]*4
    pieces = defaultdict(list)
    origins = {}
    for p in layer["pi"]:
        pieces[p["joined"]].append(p)
        origins[p["rank"]] = min(origins.get(p["rank"],p["file_byte_offset"]),p["file_byte_offset"])
    holes = [dict() for _ in ack]
    terminal_ack = [max(p["ack"] for p in layer["pi"] if p["rank"]==r) for r in range(4)]

    def retire(p):
        rank = p["rank"]
        offset = p["file_byte_offset"]-origins[rank]
        if offset<ack[rank] or offset in holes[rank]:
            raise ValueError("duplicate joined PI piece")
        holes[rank][offset]=offset+p["size"]
        while ack[rank] in holes[rank]:
            ack[rank]=holes[rank].pop(ack[rank])

    pulled = {p["issue"] for p in matches.values() if p is not None}
    for event, take, drop in backbone(layer,matches):
        a,z,kind = event["start"],event["end"],event["kind"]
        duration = z-a
        if kind == "post":
            post=next(posts)
            if (post["issue"],post["published"])!=(a,z) or sent!=post["tail_before"]:
                raise ValueError("post identity changed")
            rank = post["release"]["rank"]
            if rank and ack[rank-1] < post["predecessor_ack_bytes"]:
                raise ValueError("predecessor ACK regressed at publication")
            if seen < post["head"]:
                raise ValueError("publication lost original returned HEAD")
            now=max(now,a) if anchor_posts else now
            spill=max(spill,now-a)
            for h in range(sent+1,post["tail_after"]+1):
                job=jobs[h]
                start,end=job["service"]
                gap=(start-jobs[h-1]["service"][1] if h>first+1 and start>job["published"] else 0)
                raw=max(now+duration,raw+gap)+round((end-start)*(10000+phase)/10000)
                visible[h]=raw+job["visible"]-end
            sent=post["tail_after"]
            if sent-seen>63:
                raise ValueError("ring capacity exceeded")
        elif kind.startswith("read_") or kind=="idle":
            read=next(reads)
            if (a,z)!=(read["start"],read["end"]):
                raise ValueError("HEAD read identity changed")
            need=read["head"]
            if need>first:
                floor=visible[need]-duration//2
                delay=max(0,floor-now)
                holds+=delay
                now+=delay
            sample=now+duration//2
            seen=max(seen,max((h for h in range(first+1,sent+1)
                               if visible[h]<=sample),default=first))
            if seen<need:
                raise ValueError("required HEAD not seen")
            replayed_reads.append((a,now,seen))
        if kind=="consume":
            b=event["band"] if "band" in event else event["args"][0]
            if b in matches:
                now+=branch
            if take is not None:
                if seen<take["required_head"] or take["issue"] not in pulled:
                    raise ValueError("early PI has no returned HEAD")
                predecessor = take["rank"]-1
                if ack[predecessor] != terminal_ack[predecessor] or holes[predecessor]:
                    raise ValueError("outgoing rank has unjoined PI")
                wire=take["joined"]-take["issue"]
                end=now+max(lead+duration+active,to_len+wire)+join
                retire(take)
                joins[take["band"],take["part"]] = end
                chosen.append(dict(band=take["band"], part=take["part"], size=take["size"],
                                   src=take["cart"], slot=take["slot"], dest=take["dest"],
                                   required=take["required_head"], observed=seen,
                                   issue=now, len=now+to_len, joined=end,
                                   ack=ack[take["rank"]], old_issue=take["issue"]))
                duration=end-now
        if drop is not None:
            if kind!="sync":
                raise ValueError("removed event is not a synchronous service")
            duration=0
        now+=duration
        for p in pieces[z]:
            if p["issue"] not in pulled:
                if seen<p["required_head"]:
                    raise ValueError("original PI lost returned HEAD")
                retire(p)
                joins[p["band"],p["part"]] = now
    if next(posts,None) is not None or next(reads,None) is not None or any(holes):
        raise ValueError("calendar or ACK incomplete")
    if ack != terminal_ack:
        raise ValueError("terminal ACK changed")
    return dict(count=now, holds=holds, last_ack=ack, carries=chosen,
                posts_delay=spill, reads=replayed_reads if detail else [],
                joins=[(*key,joined) for key,joined in sorted(joins.items())] if detail else [])


def optimize(layer, bands, phase=0, extra=0, anchor_posts=True):
    bridge=RankBridge()
    eligible=candidates(layer,bands)
    common=dict(phase=phase,branch=bridge.branch,lead=bridge.lead,join=bridge.join,
                active=bridge.extra_work+extra,to_len=bridge.to_len,
                anchor_posts=anchor_posts,detail=phase==extra==0 and any(eligible.values()))
    control=retime(layer,{},**common)
    if not phase and control["count"]!=layer["count"]:
        raise ValueError("archived native clock did not reproduce")
    records=[]
    for choices in product(*((None,*parts) for parts in eligible.values())):
        # Runtime tests every boundary with a split fallback, even if a
        # ready opportunity later proves unprofitable.
        mapping=dict(zip(eligible,choices,strict=True))
        trial=retime(layer,mapping,**common)
        records.append(dict(selected=[(p["band"],p["part"]) for p in choices if p is not None],
                            saved=control["count"]-trial["count"], **trial))
    winner=max(records,key=lambda r:(r["saved"], len(r["selected"])))
    longest={b:max(ps,key=lambda p:p["size"],default=None) for b,ps in eligible.items()}
    greedy=retime(layer,longest,**common)
    return dict(baseline=control["count"], eligible={b:[(p["band"],p["part"],p["size"]) for p in ps]
                 for b,ps in eligible.items()}, optimum=winner,
                candidate_geometry=[dict(consumer=b, at=bands[b][0][0], seen=observed(layer,bands[b][0][0]),
                                         **{k:p[k] for k in ("band","part","size","cart","slot","dest",
                                                             "required_head","issue","joined","file_byte_offset")})
                                    for b,ps in eligible.items() for p in ps],
                original_joins=control["joins"] if any(eligible.values()) else [],
                longest_saved=control["count"]-greedy["count"],
                control_reads=control["reads"], choices=len(records),
                alternatives=[dict(selected=r["selected"],saved=r["saved"]) for r in records])


def bind_reference(rows, reference):
    for layer, ref in zip(rows,reference["layers"],strict=True):
        for native,display in (("first_early","first_early"),("keys","keys"),("service_keys","service_keys"),
                               ("service_to_logical","service_to_logical")):
            actual=layer[native]
            if isinstance(actual,(list,tuple)):
                actual=list(actual)
            if actual!=ref[display]:
                raise ValueError(("archived logical binding changed",layer["layer"],native))
        if layer["count"]!=ref["expert_end"]-ref["expert"]:
            raise ValueError(("archived native Count changed",layer["layer"]))
        # Matching native joins also match the original synchronous request set.
        expected=[(p["issue"],p["joined"]) for p in layer["pi"] if p["wire"] is None]
        actual=[(w["start"]-ref["expert"],w["end"]-ref["expert"]) for w in reference["waits"]
                if w["cause"]=="Synchronous read must join before use"
                and ref["expert"]<=w["start"]<ref["expert_end"]]
        if expected!=actual:
            raise ValueError(("archived synchronous joins changed",layer["layer"]))


def evaluate(root, reference):
    donors=histories(root)
    bind_reference(donors["resident1"]["trace"],reference)
    result={}
    metrics={}
    for donor, witness in donors.items():
        rows=[]
        for layer in witness["trace"]:
            bands=consumer_bands(layer)
            cases={(phase,fee):optimize(layer,bands,phase,fee)
                   for phase,fee in ((0,0),(-500,0),(500,0),(0,1000),(0,4000))}
            rows.append(dict(layer=layer["layer"], depths=layer["depths"],
                             keys=layer["keys"], service_to_logical=layer["service_to_logical"],
                             synchronous=sum(p["joined"]-p["issue"] for p in layer["pi"] if p["wire"] is None),
                             bytes=sum(p["size"] for p in layer["pi"]), pieces=len(layer["pi"]),
                             bounds={h:wire_bound(layer,bands,h) for h in (1,2)},
                             indivisible={f"{h}/{fee}":indivisible_bound(layer,bands,h,fee)
                                          for h,fee in ((1,0),(2,0),(1,2048),(2,2048))},
                             cases={f"{phase}/{fee}":x for (phase,fee),x in cases.items()},
                             posts_advance={str(phase):optimize(layer,bands,phase,anchor_posts=False)
                                            for phase in (0,-500,500)} if any(cases[0,0]["eligible"].values())
                             else {}))
        # The oracle maximizes the frozen shadow model. The runtime rule
        # chooses the longer eligible fragment by size alone.
        totals={}
        for name in rows[0]["cases"]:
            totals[name]=dict(optimum=sum(r["cases"][name]["optimum"]["saved"] for r in rows),
                              longest=sum(r["cases"][name]["longest_saved"] for r in rows))
        for phase in (0,-500,500):
            field=str(phase)
            totals[f"advance/{field}"]={k:sum(r["posts_advance"][field]["optimum"]["saved"]
                                                     if k=="optimum" else r["posts_advance"][field]["longest_saved"]
                                                     for r in rows if r["posts_advance"])
                                               for k in ("optimum","longest")}
        for h in (1,2):
            metrics[f"{donor}_wire_relaxation_h{h}_count"]=sum(r["bounds"][h]["additional"] for r in rows)
        for setting in rows[0]["indivisible"]:
            metrics[f"{donor}_indivisible_{setting}_count"]=sum(r["indivisible"][setting]["additional"] for r in rows)
        metrics[f"{donor}_best_shadow_count"]=totals["0/0"]["optimum"]
        metrics[f"{donor}_causal_longest_count"]=totals["0/0"]["longest"]
        metrics[f"{donor}_synchronous_count"]=sum(r["synchronous"] for r in rows)
        result[donor]=dict(totals=totals,layers=rows)
    return dict(metrics=metrics,runs=result)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("witness",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    result=evaluate(a.root,json.loads(a.witness.read_text()))
    a.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
