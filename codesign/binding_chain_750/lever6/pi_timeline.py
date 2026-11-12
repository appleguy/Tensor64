#!/usr/bin/env python3
"""Reconstruct every captured ring-DMA transfer and non-transfer interval.

The source stamps are CPU observations (issue brackets a register write;
completion follows a hardware edge). Non-transfer does NOT prove PI idle:
SC64, SD and Engram can independently own PI. Never call it physical bus idle.
"""
from __future__ import annotations
import argparse
import bisect
import collections
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

HZ = 46_875_000
TICKS_MS = HZ / 1000
WRAP = 1 << 32
FIELDS = ("tick", "event", "id", "detail", "irq")
EVENT_START = {1: "shared", 66: "expert"}
EVENT_END = {67: "shared", 68: "expert"}


@dataclass
class Token:
    index: int
    start: int
    end: int
    main: int
    irq: int
    lost: int
    events: list


def kv(line: str) -> dict[str, int]:
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}


def parse(log: Path) -> list[Token]:
    tokens: list[Token] = []
    prev_raw = prev_full = None
    for raw in log.read_text(errors="replace").splitlines():
        if raw.startswith("T64EDGE,TOKEN_BOUNDARY,"):
            d = kv(raw)
            if prev_raw is None:
                full = d["start"]
            else:
                shift = (d["start"] - prev_raw) % WRAP
                if shift >= WRAP // 2:
                    raise ValueError("ambiguous tick wrap between token boundaries")
                full = prev_full + shift
            tokens.append(Token(d["index"], full, full + d["elapsed"],
                                d["main"], d["irq"], d["lost_main"] + d["lost_irq"], []))
            prev_raw, prev_full = d["start"], full
        elif raw.startswith("T64EDGE,EVENT,"):
            if not tokens:
                raise ValueError("EVENT without TOKEN_BOUNDARY")
            d = kv(raw)
            delta = (d["tick"] - (tokens[-1].start % WRAP)) % WRAP
            if delta >= WRAP // 2:
                raise ValueError("ambiguous event tick wrap")
            d["absolute"] = tokens[-1].start + delta
            tokens[-1].events.append(d)
    if not tokens:
        raise ValueError("no T64EDGE token boundaries")
    if [t.index for t in tokens] != list(range(len(tokens))):
        raise ValueError("missing/out-of-order token indices")
    for t in tokens:
        if t.lost:
            raise ValueError(f"token {t.index} lost {t.lost} events; attribution invalid")
        if not (t.start <= t.end) or any(not t.start <= e["absolute"] <= t.end for e in t.events):
            raise ValueError(f"event outside token {t.index}")
        t.events.sort(key=lambda e: e["absolute"])
    return tokens


def classify(last, nxt, duration_ticks):
    if last[0] == "shared" and nxt[0] == "expert" and last[1] == nxt[1]:
        return "shared_to_expert_handoff"
    if last[0] == "expert" and nxt[0] == "shared" and nxt[1] == last[1] + 1:
        if nxt[1] % 10 == 0:
            return "next_token_route_or_tail"
        if duration_ticks >= TICKS_MS * 0.5:
            return "slot_reuse_or_compute_dependency"
        return "expert_to_next_shared_handoff"
    return "unmatched_transition"


def reconstruct(tokens):
    all_events = sorted((e for t in tokens for e in t.events), key=lambda e: e["absolute"])
    segs, open_dma, last_complete = [], None, None
    unmatched = collections.Counter()
    for e in all_events:
        op = e["event"]
        stamp = e["absolute"]
        key = e["id"]
        if op in EVENT_START:
            phase = EVENT_START[op]
            if open_dma is not None:
                raise ValueError(f"overlapping ring-DMA starts at {stamp}")
            if last_complete is not None:
                a, prior = last_complete
                if stamp < a:
                    raise ValueError("start preceding prior completion")
                if stamp > a:
                    segs.append(dict(start=a, end=stamp, category="non_ring_transfer",
                                     cause=classify(prior, (phase, key), stamp - a),
                                     prev_phase=prior[0], prev_id=prior[1],
                                     next_phase=phase, next_id=key))
            open_dma = (stamp, phase, key)
            last_complete = None
        elif op in EVENT_END:
            phase = EVENT_END[op]
            if open_dma is None:
                unmatched["completion_without_issue"] += 1
            elif open_dma[1:] != (phase, key):
                raise ValueError(f"DMA mismatch {open_dma} -> {(phase, key)}")
            else:
                segs.append(dict(start=open_dma[0], end=stamp,
                                 category="ring_DMA_observed", cause=phase,
                                 prev_phase=phase, prev_id=key,
                                 next_phase=phase, next_id=key))
            open_dma = None
            last_complete = (stamp, (phase, key))
    if open_dma:
        unmatched["issue_without_completion"] += 1
    # Each token gets an exhaustive partition: observed DMA, ring gaps,
    # and explicit unknown coverage (including first/last capture boundaries).
    starts = [t.start for t in tokens]
    out = []
    for t in tokens:
        cuts = {t.start, t.end}
        overlapping = [s for s in segs if s["start"] < t.end and s["end"] > t.start]
        for s in overlapping:
            cuts.add(max(t.start, s["start"]))
            cuts.add(min(t.end, s["end"]))
        ordered = sorted(cuts)
        for a, b in zip(ordered, ordered[1:]):
            if a == b:
                continue
            matching = [s for s in overlapping if s["start"] <= a and s["end"] >= b]
            if len(matching) > 1:
                raise ValueError(f"overlapping observations at token {t.index}")
            source = matching[0] if matching else dict(category="unobserved", cause="trace_boundary")
            rsp = sum(a <= e["absolute"] < b and e["event"] in (9, 10, 11, 120, 121)
                      for e in t.events)
            out.append(dict(token=t.index, start_ms=round((a-t.start)/TICKS_MS, 6),
                            end_ms=round((b-t.start)/TICKS_MS, 6),
                            duration_ms=round((b-a)/TICKS_MS, 6),
                            duration_ticks=b-a, category=source["category"],
                            cause=source["cause"], previous_id=source.get("prev_id", ""),
                            next_id=source.get("next_id", ""),
                            rsp_markers=rsp))
    for t in tokens:
        covered = sum(r["duration_ticks"] for r in out if r["token"] == t.index)
        if covered != t.end-t.start:
            raise ValueError(f"token {t.index} not fully partitioned")
    return out, unmatched


def summarize(tokens, rows, unmatched):
    cats = collections.defaultdict(int)
    causes = collections.defaultdict(int)
    per_token = []
    for t in tokens:
        rs = [r for r in rows if r["token"] == t.index]
        ck = collections.defaultdict(int)
        for r in rs:
            cats[r["category"]] += r["duration_ticks"]
            if r["category"] == "non_ring_transfer":
                causes[r["cause"]] += r["duration_ticks"]
            ck[r["category"]] += r["duration_ticks"]
        per_token.append(dict(index=t.index,
                              elapsed_ms=round((t.end-t.start)/TICKS_MS, 6),
                              observed_ring_ms=round(ck["ring_DMA_observed"]/TICKS_MS, 6),
                              ring_nontransfer_ms=round(ck["non_ring_transfer"]/TICKS_MS, 6),
                              unobserved_ms=round(ck["unobserved"]/TICKS_MS, 6),
                              lost=t.lost))
    stable = per_token[1:-1]  # token 0 overlaps prefill; 127 has end-of-context drain
    ms = lambda ticks: round(ticks/TICKS_MS, 6)
    gaps = sorted((r for r in rows if r["category"] == "non_ring_transfer"),
                  key=lambda r: -r["duration_ticks"])
    return dict(source="T64EDGE CPU-observed ring events; not PI_STATUS bus edges",
                measured_on="separate traced physical run, not 783.774520-ms control",
                ticks_per_second=HZ, tokens=len(tokens), stable_tokens=len(stable),
                missing=unmatched, all_token_partition_ms={k: ms(v) for k, v in cats.items()},
                ring_gap_candidate_causes_ms={k: ms(v) for k, v in causes.items()},
                stable_mean={k: round(sum(t[k] for t in stable)/len(stable), 6)
                             for k in ("elapsed_ms", "observed_ring_ms",
                                       "ring_nontransfer_ms", "unobserved_ms")} if stable else {},
                max_observed_gaps=gaps[:12], per_token=per_token,
                warnings=["Not ring-transferring may include SD/Engram/USB activity; no causal PI-idle proof.",
                          "Both issue/completion are CPU software observations; IRQ completion lags actual PI idle.",
                          "The traced ROM changes runtime overhead. Compare paired trace and untraced controls.",
                          "No W7_NO_ISSUE nor ring retirement edges in token-events trace; need cause probe."])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("guest_usb", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    tokens = parse(args.guest_usb)
    rows, missing = reconstruct(tokens)
    if any(t.lost for t in tokens):
        raise ValueError("capture lost events")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "PI_INTERVALS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "duration_ticks"], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: v for k, v in row.items() if k != "duration_ticks"})
    (args.output / "PI_TIMELINE.json").write_text(
        json.dumps(summarize(tokens, rows, missing), indent=2) + "\n")
    print(json.dumps(dict(tokens=len(tokens), intervals=len(rows),
                          stable_mean=summarize(tokens, rows, missing)["stable_mean"],
                          cause_totals=summarize(tokens, rows, missing)["ring_gap_candidate_causes_ms"]),
                     sort_keys=True))


if __name__ == "__main__":
    main()
