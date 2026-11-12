"""Counterfactual source-grounded Tick sensitivities for b-7bk K-bank DMA lever.

These re-price the canonical two-token DAG without changing dependencies.
K-bank coalescing has an important timing-topology omission: its one 1KiB
prefetch is issued ahead of both 512B compute bodies, which the baseline
512B graph cannot express. Results are explicitly NON-CERTIFIED sensitivities,
not console predictions or a calibrated DMA overlap model.
"""
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import re
from types import SimpleNamespace

from codesign.tick_e2e.predict_generalization import (
    check_independent_pi_document, make_prices,
)
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.service_catalog import price_graph
from codesign.tick_e2e.spec import Spec
from codesign.tick_e2e.test_compiler import supported
from codesign.tick_e2e.token_sequence import compile_sequence
from codesign.tick_e2e.study_unpriced_pricing import price_new_services

OUT = Path(__file__).with_name("TICK_PREDICTIONS.json")
TICKS_PER_MS = 46875
K_BANK = re.compile(r"^t[01]\.p\d+\.attention\.key[0-7]\.(?:half0|execute)\.sp\.bank(\d+)$")


def predict(graph, prices, label):
    spans = replay(replace(graph, complete=True, omissions=()), {}, event_prices=prices)
    boundaries = {x.event_id: x.end for x in spans if x.event_id in
                  ("t0.token.bookkeeping_and_sync", "t1.token.bookkeeping_and_sync")}
    period = boundaries["t1.token.bookkeeping_and_sync"] - boundaries["t0.token.bookkeeping_and_sync"]
    resources = defaultdict(int)
    for s in spans:
        if s.event_id.startswith("t1."):
            for res in s.resources:
                resources[res] += s.end - s.start
    return dict(name=label, cadence_ms=round(period / TICKS_PER_MS, 6),
                resource_load_ms={k:round(v / TICKS_PER_MS, 6) for k,v in sorted(resources.items())},
                resource_load_over_cadence_pct={k:round(v * 100 / period, 3) for k,v in sorted(resources.items())})


def changed(graph, source, mode, edge):
    result = dict(source)
    counts = Counter()
    for event in graph.events:
        if not event.id.startswith(("t0.", "t1.")) or event.service_ref is None:
            continue
        match = K_BANK.match(event.id)
        new = None
        if mode == "kbank512upper" and match:
            new = 115  # measured 512B read upper observation; catalog otherwise uses lower=25
        elif mode in ("kbank1024","kbank1024_lower") and match:
            new = (81 if mode == "kbank1024_lower" else 169) if int(match[1]) % 2 == 0 else 0
        elif mode.startswith("pi_traffic_") and event.operation == "pi_weight":
            ratio = int(mode.rsplit("_", 1)[1])
            if ratio not in (75, 80, 85, 90, 95):
                raise ValueError("unsupported PI sensitivity")
            new = (result[event.id].value * ratio + 99) // 100
        elif mode == "key_body_zero" and event.operation == "rsp_attention_chunk" and ".attention.key" in event.id:
            new = 0
        elif mode == "value_body_zero" and event.operation == "rsp_attention_chunk" and ".attention.value" in event.id:
            new = 0
        elif mode == "attention_body_zero" and event.operation == "rsp_attention_chunk":
            new = 0
        elif mode == "softmax_zero" and event.operation == "ordered_softmax_quant":
            new = 0
        elif mode.startswith("rsp_group_") and event.operation == "rsp_scaled_i4_group":
            cut = int(mode.removeprefix("rsp_group_").removesuffix("pct"))
            if cut not in (10, 50, 75):
                raise ValueError("unsupported RSP-group sensitivity")
            new = (result[event.id].value * (100-cut) + 99) // 100
        elif mode == "cpu_half" and event.resources == ("cpu",):
            new = (result[event.id].value + 1) // 2
        elif mode == "sp_dma_zero" and event.resources == ("sp_dma",):
            new = 0
        if new is not None:
            existing = result[event.id]
            if new != existing.value:
                result[event.id] = replace(existing, value=new)
            counts[event.operation] += 1
    return result, dict(counts)


def main():
    check_independent_pi_document()
    print("GRAPH",flush=True)
    graph = compile_sequence(Spec.from_dict(supported()), 2,
                             first_token=False, expanded_g3=True,
                             cross_token_prefetch=True)
    single = SimpleNamespace(events=tuple(replace(e,id=e.id.split(".",1)[1])
                                         for e in graph.events if e.id.startswith("t0.")),
                             complete=False, omissions=())
    base = price_graph(single, cache_profile="hot-traced",tile_profile="synthetic-cold",
                       unpack_profile="synthetic-cold",wb_profile="dirty-traced",
                       scaled_group_profile="synthetic-resident",numerics_profile="synthetic-warm",
                       dma_profile="pi_idle_lower")
    lower, _, _ = price_new_services(single,base.prices,"lower")
    upper, _, skipped = price_new_services(single,base.prices,"upper")
    scenarios=[("baseline_upper",None,"upper"),
               ("kbank512_observed_upper","kbank512upper","upper"),
               ("kbank1024_upper","kbank1024","upper"),
               ("kbank1024_lower","kbank1024_lower","upper"),
               ("pi_traffic_95pct","pi_traffic_95","upper"),
               ("pi_traffic_90pct","pi_traffic_90","upper"),
               ("pi_traffic_85pct","pi_traffic_85","upper"),
               ("pi_traffic_80pct","pi_traffic_80","upper"),
               ("pi_traffic_75pct","pi_traffic_75","upper"),
               ("key_body_zero","key_body_zero","upper"),
               ("value_body_zero","value_body_zero","upper"),
               ("attention_body_zero","attention_body_zero","upper"),
               ("softmax_zero","softmax_zero","upper"),
               ("rsp_group_10pct","rsp_group_10pct","upper"),
               ("rsp_group_50pct","rsp_group_50pct","upper"),
               ("rsp_group_75pct","rsp_group_75pct","upper"),
               ("cpu_half","cpu_half","upper"),
               ("sp_dma_zero","sp_dma_zero","upper")]
    rows=[]
    for name,mechanism,edge in scenarios:
        original = upper if edge=="upper" else lower
        prices, _ = make_prices(graph,original,"dom1_fast_5_4_15_0")
        count = {}
        if mechanism:
            prices,count = changed(graph,prices,mechanism,edge)
        print("REPLAY",name,flush=True)
        r=predict(graph,prices,name)
        r["modified_events_per_token"]={k:v//2 for k,v in count.items()}
        r["price_edge"]=edge
        rows.append(r)
        print(name,r["cadence_ms"],flush=True)
    baseline=next(x for x in rows if x["name"]=="baseline_upper")["cadence_ms"]
    upper_bank_baseline=next(x for x in rows if x["name"]=="kbank512_observed_upper")["cadence_ms"]
    for r in rows:
        ref = upper_bank_baseline if r["name"]=="kbank1024_upper" else baseline
        r["comparison_baseline_ms"]=ref
        r["saving_vs_upper_ms"]=round(ref-r["cadence_ms"],6)
    OUT.write_text(json.dumps(dict(schema="t64_kbank1024_tick_sensitivity_v1",
        provenance="Tick graph, measured PI, conditional SP DMA poll envelopes and in-situ K/V body prices",
        graph_event_count=len(graph.events), remaining_unpriced_count_per_token=2472,
        baseline_physical_ms=783.78, baseline_tick_upper_ms=baseline,
        limitation="Original DMA topology reused. Catalog uses 512B K-bank 25-tick busy-lower; optional 512B upper uses 115-tick observed-upper; new 1KiB busy-lower=81 and observed-upper=169. PI-size scenarios unrealistically scale total raw PI time with ZERO decompression cost or traffic changes elsewhere. K-bank issue/wait rewiring and PI/RSP/SP DMA contention are NOT modeled. Other unpriced services are diagnostic-zero, not proven zero. No real trained routing, I-cache or console result.",
        unpriced_operation_shapes={str(k):v for k,v in skipped.items()},
        rows=rows),sort_keys=True,indent=2)+"\n")
    print("DONE",OUT,flush=True)


if __name__=="__main__":
    main()
