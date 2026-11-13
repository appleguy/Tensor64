#!/usr/bin/env python3
"""Ingest opt-in G3 Tick CPU/PI evidence without fabricating RSP or SP-DMA service.

Output contains provenance-tagged measured CPU-span candidates, a causality
ledger, and mandatory unpriced device obligations. No Tick certification claim:
CPU CP0 times cannot measure exclusive RSP execution or SP-DMA occupancy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

CP0_HZ = 46_875_000
CP0_TICKS_PER_MS = CP0_HZ / 1000
CP0_WRAP = 1 << 32
SCHEMA = "g3-tick-physical-inputs-v1"
KIND_NAMES = (
    "chain_poll_cpu", "pi_isr_dispatch_cpu", "rsp_submit_cpu",
    "rsp_syncpoint_issue_cpu", "rsp_flush_cpu", "softmax_quant_cpu",
    "value_ordered_reduce_cpu", "rsp_sync_wait_inclusive",
    "expert_q6_convert_cpu", "cache_cpu",
)
GRAPH_OP = (
    "cpu_ring_poll", "cpu_interrupt_dispatch", "rsp_submit",
    "rsp_syncpoint_issue", "rsp_flush", "ordered_softmax_quant",
    "checked_ordered_add", None, "q6_to_float", "cache_operation",
)
SOFTWARE_CLAIM = {
    0: "interrupt_masked_cpu_poll_span",
    1: "pi_interrupt_handler_cpu_span",
    2: "cpu_submit_call_span_possible_irq_preemption",
    3: "cpu_syncpoint_call_span_possible_irq_preemption",
    4: "cpu_flush_call_span_possible_irq_preemption",
    5: "cpu_arithmetic_span_possible_irq_preemption",
    6: "cpu_arithmetic_span_possible_irq_preemption",
    7: "inclusive_cpu_observed_rsp_wait_not_cpu_service",
    8: "cpu_conversion_span_possible_irq_preemption",
    9: "cpu_cache_call_span_possible_irq_preemption",
}
UNPRICED_HARDWARE = {
    "rsp_command_start": "CPU only records queue submission; a command may wait behind others",
    "rsp_command_end": "CPU syncpoint completion is an observation after RSP finish",
    "rsp_attention_chunk": "requires guest-side RSP body clocks; CPU SP status is a sample",
    "sp_input_dma_activation": "requires bounded physical SP DMA start/end",
    "sp_input_dma_attention_vector": "requires bounded physical SP DMA start/end",
    "sp_input_dma_sums": "requires bounded physical SP DMA start/end",
    "sp_output_dma": "requires bounded physical SP DMA start/end",
    "pi_physical_busy": "PI issue/complete are CPU observations, not bus edges",
}

def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([a-zA-Z_][a-zA-Z_0-9]*)=([^,\s]+)", line))


def int_field(row: dict, key: str) -> int:
    if key not in row:
        raise ValueError(f"missing {key}: {row}")
    return int(row[key], 10)


def read_t75(path: Path) -> list[tuple[str, ...]]:
    out = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            x = line.split()
            if len(x) != 9:
                raise ValueError(f"invalid 9-column T75 record: {line[:120]!r}")
            out.append(tuple(x))
    if len(out) != 128 or [int(x[0]) for x in out] != list(range(128)):
        raise ValueError("T75 evidence must contain 128 ordered token IDs")
    return out


def verify_t75(actual: Path | None, reference: Path | None, guards: Path | None) -> dict:
    gate = {"t75_exact": None, "t75_count": 0,
            "guard_checked": None, "guard_passed": None,
            "fully_verified": False}
    if actual is not None or reference is not None:
        if actual is None or reference is None:
            raise ValueError("both --t75 and --expected-t75 must be supplied")
        a, b = read_t75(actual), read_t75(reference)
        gate["t75_count"] = len(a)
        gate["t75_exact"] = a == b
        if a != b:
            mismatch = next(i for i, (x, y) in enumerate(zip(a,b)) if x != y)
            raise ValueError(f"full-logit T75 mismatch at token {mismatch}")
    if guards is not None:
        info=json.loads(guards.read_text())
        gate["guard_checked"] = int(info["checked"])
        gate["guard_passed"] = int(info["passed"])
        if gate["guard_checked"]!=255 or gate["guard_passed"]!=255:
            raise ValueError("guard receipt is not exact 255/255")
    gate["fully_verified"] = (gate["t75_exact"] is True and
                              gate["guard_checked"] == gate["guard_passed"] == 255)
    return gate


def verify_physical_result(path: Path, reference: Path | None) -> dict:
    """The existing guarded hardware runner compares all 128 IDs/logit CRCs."""
    if reference is None:
        raise ValueError("--physical-result also requires --expected-t75")
    r=json.loads(path.read_text())
    if (r.get("passed") is not True or r.get("physical") is not True or
        r.get("synthetic_untrained") or r.get("errors") or r.get("mismatches")):
        raise ValueError("physical runner did not pass real guarded T75")
    tok=r.get("tokens",[])
    expected=read_t75(reference)
    if len(tok)!=128:
        raise ValueError("physical result missing 128 tokens")
    for i,(rec,exp) in enumerate(zip(tok,expected)):
        if (int(rec["index"]) != i or rec["input"] != exp[1] or
            rec["id"] != exp[2] or rec["crc"].lower() != exp[3].lower()):
            raise ValueError(f"physical T75 oracle mismatch at token {i}")
    if r.get("runtime_guard")!="T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok":
        raise ValueError("missing 255/255 physical memory guards")
    done=r.get("done","")
    if not isinstance(done,str) or not done.startswith("T64BENCH,G3_SUSTAINED_DONE,"):
        raise ValueError("missing physical sustained completion")
    info=fields(done)
    if int_field(info,"tokens")!=128:
        raise ValueError("physical completion has wrong token count")
    highwater=int_field(info,"rdram_highwater_bytes")
    if highwater>7_597_480:
        raise ValueError("physical RDRAM high-water exceeds strict 7,597,480-byte cap")
    times=[int(rec["total_ticks"]) for rec in tok]
    if any(t<=0 for t in times):
        raise ValueError("invalid measured token ticks")
    return {
        "t75_exact":True, "t75_count":128, "guard_checked":255,
        "guard_passed":255, "fully_verified":True,
        "source":"run_sustained_physical.py/result.json",
        "physical_wall_ms_per_token":round(sum(times)/len(times)/CP0_TICKS_PER_MS,6),
        "physical_wall_ms_total":round(sum(times)/CP0_TICKS_PER_MS,6),
        "rdram_highwater_bytes":highwater,
    }


def decode(log: Path, t75=None, reference=None, guards=None, physical_result=None) -> tuple[list[dict], dict]:
    config, services, meta, events = [], [], [], []
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("T64TICK,CONFIG,"):
            config.append(fields(line))
        elif line.startswith("T64TICK,SERVICE,"):
            services.append(fields(line))
        elif line.startswith("T64EDGE,META,"):
            meta.append(fields(line))
        elif line.startswith("T64EDGE,EVENT,"):
            d = fields(line)
            events.append({x: int_field(d,x) for x in ("tick","event","id","detail","irq")})
    if len(config)!=1 or len(meta)!=1:
        raise ValueError("expected one T64TICK CONFIG and one T64EDGE META")
    c,m=config[0],meta[0]
    source_schema=int_field(c,"schema")
    if source_schema not in (1,2) or int_field(c,"cp0_hz")!=CP0_HZ:
        raise ValueError("unexpected Tick evidence schema or CPU clock")
    capture_mode, class_mask = "legacy", None
    if source_schema==2:
        capture_mode=c.get("detail_mode")
        class_mask=int_field(c,"detail_class_mask")
        if (int_field(c,"journal_main")!=704 or
            int_field(c,"journal_irq")!=192 or
            class_mask<0 or class_mask>=(1<<len(KIND_NAMES))):
            raise ValueError("unknown schema2 journal geometry or class mask")
        if capture_mode=="route" and class_mask!=0:
            raise ValueError("route mode must not contain CPU-class detail")
        if capture_mode=="cpu" and (class_mask.bit_count() not in (1,2)):
            raise ValueError("CPU mode must select exactly one or two classes")
        if capture_mode not in ("route","cpu"):
            raise ValueError("unknown class-selected capture mode")
    if int_field(c,"timed_tokens")!=128 or c.get("detail_positions")!="126:127":
        raise ValueError("not the pinned 128-token, two-position detailed sample")
    if int_field(m,"lost_main") or int_field(m,"lost_irq"):
        raise ValueError("T64EDGE has silently lost service events")
    if len(services)!=len(KIND_NAMES):
        raise ValueError("missing or duplicated T64TICK SERVICE class")
    if int_field(m,"main")+int_field(m,"irq")!=len(events):
        raise ValueError("T64EDGE count mismatch")
    if not events:
        raise ValueError("no event timestamps")
    if source_schema==2:
        route_events={1,66,67,68,69,72,73,81,82,85,86,91,92,93}
        for e in events:
            code=e["event"]
            if code in (83,84): continue
            if capture_mode=="route":
                if code not in route_events:
                    raise ValueError(f"route capture leaked CPU/unexpected event {code}")
            elif 96<=code<=115:
                if not (class_mask & (1<<((code-96)//2))):
                    raise ValueError(f"non-selected CPU class event {code}")
            elif code in (118,119):
                if not (class_mask & (1<<7)):
                    raise ValueError("SP status captured without wait class")
            else:
                raise ValueError(f"CPU capture leaked route/unexpected event {code}")
    service_rows=[]
    for kind,s in sorted((int_field(x,"kind"),x) for x in services):
        if kind != len(service_rows) or s.get("name") != KIND_NAMES[kind]:
            raise ValueError("Tick class numbering/name mismatch")
        calls,ticks=int_field(s,"calls"),int_field(s,"ticks")
        if calls<0 or ticks<0 or (calls==0)!=(ticks==0):
            raise ValueError("inconsistent Tick call/time totals")
        ms=ticks/CP0_TICKS_PER_MS
        service_rows.append({
            "kind":kind,"name":KIND_NAMES[kind],"tick_graph_operation":GRAPH_OP[kind],
            "calls":calls,"ticks":ticks,"ms_total":round(ms,6),
            "ms_per_timed_token":round(ms/128,6),
            "ms_per_call":round(ms/calls,9) if calls else None,
            "evidence_scope":SOFTWARE_CLAIM[kind],
            "can_assign_verified_exclusive_price":False,
            "source":"T64TICK,SERVICE",
        })
    # The two-token bounded ring is merged across the main and IRQ producers.
    # A single CP0 wrap is acceptable; a gap >=2^31 counts is ambiguous.
    first=events[0]["tick"]
    previous=None
    for e in events:
        tick=(e["tick"]-first)%CP0_WRAP
        if tick >= CP0_WRAP//2 or (previous is not None and tick < previous):
            raise ValueError("non-monotonic/ambiguous two-token event clock")
        e["clock_ticks"]=tick
        previous=tick
    starts,intervals={},[]
    sampled=Counter()
    for e in events:
        code=e["event"]
        if 96<=code<=115:
            kind=(code-96)//2
            key=(kind,e["id"])
            if (code-96)%2==0:
                if key in starts:
                    raise ValueError(f"nested/repeated Tick start: {key}")
                starts[key]=e
            else:
                if key not in starts:
                    raise ValueError(f"unmatched Tick end {key}")
                begin=starts.pop(key)
                if e["clock_ticks"]<begin["clock_ticks"]:
                    raise ValueError("negative Tick service span")
                dt=e["clock_ticks"]-begin["clock_ticks"]
                sampled[kind]+=1
                intervals.append({
                    "type":"cpu_sample", "operation":KIND_NAMES[kind],
                    "id":e["id"],"source_irq":e["irq"],
                    "begin_tick":begin["clock_ticks"],
                    "end_tick":e["clock_ticks"],
                    "duration_ms":round(dt/CP0_TICKS_PER_MS,6),
                    "scope":SOFTWARE_CLAIM[kind],
                })
    if starts:
        raise ValueError(f"truncated service begin records: {list(starts)[:8]}")
    routes=defaultdict(list)
    eligibility=defaultdict(list)
    issues=defaultdict(list)
    programmed=defaultdict(list)
    retires=defaultdict(list)
    refusals=Counter()
    status_samples=Counter()
    for e in events:
        op,key=e["event"],e["id"]
        if op==91: routes[key].append(e)
        if op in (72,73): eligibility[key].append(e)
        if op in (1,66,90): issues[key].append(e)
        if op in (92,93): programmed[key].append(e)
        if op in (81,82): retires[key].append(e)
        if op in (69,85,86): refusals[(op,e["detail"])]+=1
        if op in (118,119): status_samples[(op,e["detail"])]+=1
    for k in sorted(issues):
        for i in issues[k]:
            if i["event"]==90: continue  # pre-expert diagnostic; use event 66 for issue
            token=k//10
            prior=[x for x in routes[token] if x["clock_ticks"]<=i["clock_ticks"]]
            ready=[x for x in eligibility[k] if x["clock_ticks"]<=i["clock_ticks"]]
            post=[x for x in programmed[k] if x["clock_ticks"]>=i["clock_ticks"]]
            pub=prior[-1] if prior else None
            elig=ready[-1] if ready else None
            prog=post[0] if post else None
            intervals.append({
                "type":"route_to_pi_issue","token":token,"load":k,
                "phase":"shared" if i["event"]==1 else "expert",
                "route_to_issue_ms":round((i["clock_ticks"]-pub["clock_ticks"])/CP0_TICKS_PER_MS,6) if pub else None,
                "eligible_to_issue_ms":round((i["clock_ticks"]-elig["clock_ticks"])/CP0_TICKS_PER_MS,6) if elig else None,
                "issue_to_programmed_ms":round((prog["clock_ticks"]-i["clock_ticks"])/CP0_TICKS_PER_MS,6) if prog else None,
                "proven_route_publication":pub is not None,
                "proven_eligibility_at_sample":elig is not None,
                "physical_pi_occupancy_ms":None,
            })
    if physical_result is not None and (t75 is not None or guards is not None):
        raise ValueError("select either --physical-result or standalone --t75/--guards")
    gate=(verify_physical_result(physical_result,reference) if physical_result is not None
          else verify_t75(t75,reference,guards))
    stats={
        "schema":SCHEMA,"capture":str(log),"status":"CAPTURE_INGESTED_UNCERTIFIED",
        "timed_tokens":128,"detailed_token_positions":[126,127],
        "source_schema":source_schema, "detail_mode":capture_mode,
        "detail_class_mask":class_mask,
        "edge_event_count":len(events),"lost_events":0,
        "service_classes":service_rows,
        "pair_count_by_kind":{KIND_NAMES[k]:v for k,v in sorted(sampled.items())},
        "route_to_pi_intervals":sum(x["type"]=="route_to_pi_issue" for x in intervals),
        "route_publications":sum(map(len,routes.values())),
        "eligibility_stamps":sum(map(len,eligibility.values())),
        "retirement_stamps":sum(map(len,retires.values())),
        "refusal_samples":{f"{k[0]}_{k[1]}":v for k,v in sorted(refusals.items())},
        "sp_status_samples":{f"{k[0]}_{k[1]}":v for k,v in sorted(status_samples.items())},
        "verification":gate,
        "unpriced_hardware":UNPRICED_HARDWARE,
        "observed_cpu_ms_per_token_not_exclusive":round(sum(
            x["ms_per_timed_token"] for x in service_rows if x["kind"] not in (7,)),6),
        "cpu_utilization_percent":None,"rsp_utilization_percent":None,
        "sp_dma_utilization_percent":None,"pi_utilization_percent":None,
        "token_wall_ms":gate.get("physical_wall_ms_per_token"),
        "rdram_highwater_bytes":gate.get("rdram_highwater_bytes"),
        "instrumentation_overhead_ms":None,
        "certificate_valid":False,
        "warning":"One bounded two-token trace and CPU software-bracketed aggregates do not furnish exclusive RSP/SP DMA or physical PI clocks. Main CPU brackets can include IRQ preemption; route publication and eligibility are samples. Treat as pricing candidates only.",
    }
    return intervals,stats



def write_guarded_result(source: Path, destination: Path, report: dict) -> None:
    """Add top-level high-water to a verified COPY, leaving raw capture immutable."""
    gate=report["verification"]
    if gate.get("fully_verified") is not True:
        raise ValueError("cannot enrich result.json without full T75 + 255 guards")
    highwater=gate["rdram_highwater_bytes"]
    if type(highwater) is not int or not 0 < highwater <= 7_597_480:
        raise ValueError("invalid high-water for guarded result")
    enriched=json.loads(source.read_text())
    if enriched.get("passed") is not True:
        raise ValueError("refuse to enrich a failed raw capture")
    if ("rdram_highwater_bytes" in enriched and
            enriched["rdram_highwater_bytes"]!=highwater):
        raise ValueError("high-water in source result.json conflicts with telemetry")
    enriched["rdram_highwater_bytes"]=highwater
    enriched["rdram_strict_limit_bytes"]=7_597_480
    enriched["rdram_headroom_bytes"]=7_597_480-highwater
    enriched["tick_evidence_validation"]={
        "schema":SCHEMA,"source_schema":report["source_schema"],
        "detail_mode":report["detail_mode"],"detail_class_mask":report["detail_class_mask"],
        "lost_main":0,"lost_irq":0,"t75_exact":True,"guards_255":True,
        "price_certificate_valid":False,
    }
    destination.write_text(json.dumps(enriched,indent=2,sort_keys=True)+"\n")

def main() -> None:
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("guest_usb",type=Path)
    pa.add_argument("--out",type=Path,required=True)
    pa.add_argument("--t75",type=Path)
    pa.add_argument("--expected-t75",type=Path)
    pa.add_argument("--guards",type=Path)
    pa.add_argument("--physical-result",type=Path)
    args=pa.parse_args()
    intervals,report=decode(args.guest_usb,args.t75,args.expected_t75,args.guards,
                            args.physical_result)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"TICK_PRICE_INPUTS.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    if args.physical_result is not None:
        write_guarded_result(args.physical_result,args.out/"result.json",report)
    cols=("type","operation","id","source_irq","begin_tick","end_tick","duration_ms",
          "scope","token","load","phase","route_to_issue_ms",
          "eligible_to_issue_ms","issue_to_programmed_ms",
          "proven_route_publication","proven_eligibility_at_sample","physical_pi_occupancy_ms")
    with (args.out/"TICK_CAPTURE_INTERVALS.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        writer.writerows(intervals)
    print(json.dumps({k:report[k] for k in ("status","edge_event_count","lost_events",
                                           "route_to_pi_intervals","certificate_valid")},sort_keys=True))


if __name__=="__main__":
    main()
