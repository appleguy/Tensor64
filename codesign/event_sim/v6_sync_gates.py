"""Attribute V6 expert synchronous envelopes at preceding-consumer entry.

The prior PI and the sampled HEAD are evidence about an earlier issue
opportunity. They do not give independent elapsed savings or an MMIO clock.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import re

SYNC = "Synchronous read must join before use"
BAND = re.compile(r"L(\d+) B(\d+) · (\d+) B · (.*)")
SLOT = re.compile(r"slot (\d+)")
USE = re.compile(r"L(\d+) rank \d+ · \w+ · band (\d+) · CPU, RSP and SP DMA")
HEAD = re.compile(r"L(\d+) (?:Observed|early) HEAD (\d+)\b")
JOIN = re.compile(r"L(\d+) PI join · ACK")
NEED = re.compile(r"L(\d+) band (\d+) needs HEAD")


def classify(trace):
    """Map wait index to checkpoint evidence, including older display-only traces."""
    waits = trace.get("waits", ())
    ids = [i for i,w in enumerate(waits) if w["cause"] == SYNC]
    if not ids:
        return {}
    starts = {x["layer"]:x["expert"] for x in trace.get("layers", ())}
    uses, heads, joins, carries = (defaultdict(list) for _ in range(4))
    spans, needed = {}, defaultdict(set)
    for a,b,units,label in sorted(trace["spans"], key=lambda s:s[0]):
        if "consumer" in units and (m := USE.fullmatch(label)):
            uses[int(m[1]),int(m[2])].append((a,b))
        if "cpu" in units and (m := HEAD.match(label)) and "pending" not in label:
            heads[int(m[1])].append((b,int(m[2])))
        if "cpu" in units and (m := JOIN.match(label)):
            joins[int(m[1])].append((a,b))
        if "pi" in units and (m := BAND.fullmatch(label)):
            layer,band,size = map(int,m.groups()[:3])
            if m[4].endswith("synchronous service including host"):
                slot = SLOT.search(m[4])
                spans[a,b] = layer,band,size,int(slot[1]) if slot else None
            elif m[4].endswith("prefetch") or " during " in m[4]:
                carries[layer,band].append((a,b))
    for w in waits:
        if (m := NEED.match(w["task"])) and "required_head" in w:
            needed[int(m[1]),int(m[2])].add(w["required_head"])

    def observed(layer, t):
        if t is None:
            return None
        samples = heads[layer]
        i = bisect_right(samples,(t,float("inf")))
        return samples[i-1][1] if i else None

    rows, first = {}, {}
    for i in sorted(ids,key=lambda i:waits[i]["start"]):
        w = waits[i]
        a,b = w["start"],w["end"]
        piece = w.get("pi_piece")
        display = spans.get((a,b))
        if piece is None and display is None:
            rows[i] = dict(gate="missing_clocks", layer=None, size=None)
            continue
        if piece is not None:
            fields = tuple(piece[k] for k in ("layer","band","size","slot"))
            if display and fields != display:
                raise ValueError("synchronous PI metadata differs from trace")
            if piece["head"] < piece["required_head"]:
                raise ValueError("synchronous PI before required HEAD")
        else:
            fields = display
        layer,band,size,slot = fields
        key = layer,band
        prev = uses[layer,band-1]
        check = prev[0][0] if prev else starts.get(layer) if band==0 else None
        old = piece.get("prior_band") if piece and "prior_band" in piece else (
            band-2 if slot==band%2 and band>=2 else None)
        earlier = uses[layer,old]
        released = earlier[-1][1] if earlier else None
        sample = observed(layer,check)
        current = piece["head"] if piece else observed(layer,a)
        required = piece["required_head"] if piece else (
            next(iter(needed[key])) if len(needed[key])==1 else None)
        wire = next((x for x in reversed(carries[key]) if x[1]<=a),None)
        join = next((end for start,end in joins[layer] if wire[1]<=start<end<=a),None) if wire else None
        hidden = 0
        # A split band gets one previous-consumer opportunity. Only its first
        # fragment can take that opportunity under the one-issue policy.
        if key in first:
            gate = rows[first[key]]["gate"]
        elif check is None or (slot != band%2 and not (piece and "prior_band" in piece)):
            gate = "missing_clocks"
        elif released is not None and released>check:
            gate = "destination_live"
        elif wire and prev and wire[0]<prev[-1][1] and (join or wire[1])>=check:
            gate = "prior_pi_join_restore"
            hidden = sum(max(0,min(end,wire[1])-max(start,wire[0])) for start,end in prev)
        elif sample is None:
            gate = "missing_clocks"
        elif required is not None and sample<required:
            gate = "source_HEAD"
        elif old is not None and released is None:
            gate = "missing_clocks"
        elif wire or (piece and piece.get("part",0)!=0):
            gate = "no_proven_gate_at_checkpoint"
        elif required is not None or current==sample:
            gate = ("first_band_entry_policy" if band==0 else
                    "rank_entry_policy" if band%28==0 else "no_proven_gate_at_checkpoint")
        else:
            gate = "missing_clocks"
        rows[i] = dict(gate=gate, layer=layer, band=band, size=size, slot=slot,
                       checkpoint=check, previous_slot_band=old, previous_slot_end=released, required_head=required,
                       observed_head=sample, issue_head=current, previous_join=join,
                       hidden_wire_ticks=hidden, inherited_from=first.get(key),
                       source="scheduler" if piece else "legacy spans")
        first.setdefault(key,i)
    return rows


def summarize(rows, waits, sd_ticks, scale):
    groups = defaultdict(Counter)
    targets = []
    parts = Counter(first for row in rows.values() if (first:=row.get("inherited_from")) is not None)
    for i,row in rows.items():
        ticks = waits[i]["end"]-waits[i]["start"]
        group = groups[row["gate"]]
        group.update(ticks=ticks, pieces=1, bytes=row["size"] or 0)
        if row["gate"]=="rank_entry_policy" and row["inherited_from"] is None:
            targets.append(dict(wait=i, **row, envelope_ms=ticks/scale,
                                synchronous_parts=1+parts[i],
                                excluded_by_whole_band_rule=parts[i]>0))
    if sum(sd_ticks.values()) != sum(g["ticks"] for g in groups.values()):
        raise ValueError("synchronous PI coverage differs from overlapping SD states")
    return dict(by_gate={k:dict(g,ms=g["ticks"]/scale) for k,g in groups.items()},
                parallel_sd_ms={k:v/scale for k,v in sd_ticks.items()},
                carried_inside_consumer_ms=sum(r.get("hidden_wire_ticks",0) for r in rows.values())/scale,
                first_fragment_candidates=targets,
                basis="Preceding consumer entry, scheduler slot history or legacy parity, one carry per band. "
                      "Join and restore are unresolved within the envelope. Candidates confer no wall credit.")
