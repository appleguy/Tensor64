#!/usr/bin/env python3
"""Generate an exhaustive event-kind pricing ledger and archive exact graphs."""
import collections
import hashlib
import json
from pathlib import Path
import zipfile

from shadow_decoder import dump, expand_microtrace

HERE=Path(__file__).resolve().parent
results=HERE/'results'
summary=json.loads((results/'summary.json').read_text())
graphs=sorted(results.glob('graph_*.json'))
counts=collections.Counter()
bytes_by_kind=collections.defaultdict(collections.Counter)
example=None
graph_manifest=[]
micro_nodes_checked=0
for p in graphs:
 data=json.loads(p.read_text())
 for e in data['events']:
  counts[e['kind']]+=1
  bytes_by_kind[e['kind']].update(e['bytes'])
  if e.get('microtrace'):
   micro_bytes=collections.Counter()
   micro_macs=0
   for node in expand_microtrace(e):
    micro_bytes.update(node['bytes'])
    micro_macs+=node['macs']
    micro_nodes_checked+=1
   assert all(e['bytes'][k]==n for k,n in micro_bytes.items())
   if e['kind']=='matrix.tiled':
    assert micro_macs==e['bytes']['macs']
    regions=list(e['microtrace']['dmem_regions'].values())
    assert all(0<=a and a+n<=4096 for a,n in regions)
    assert all(not (a<b+nb and b<a+na) for i,(a,na) in enumerate(regions) for b,nb in regions[i+1:])
 if data['m']==8 and data['context']==256 and data['route_mode']=='causal':
  example=data
 b=p.read_bytes()
 graph_manifest.append(dict(path=p.name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
groups=[
 (1,['pi.issue','pi.complete'], 'PI service and reload policy',
  'Actual address/size/alignment classes, issue overhead, cache state and PI/SP/CPU/SD contention; '+
  'single staging reloads each distinct bank on both loops.',
  '11.7 MB/s T64-Q1 is a historical double-buffered-pipeline rate, not a candidate service maximum.'),
 (2,['matrix.tiled','matrix.metadata','view.weight'], 'Exact matrix, tiling and materialized-view work',
  'Production-Q6 numerical ABI, shapes, lane gathers, tails, metadata, output accumulation and full memory copies.',
  'Q6 32x512 diagnostic captures and GEMV rates do not price this complete candidate/ABI; all remain UNPRICED.'),
 (3,['rsp.overlay_swap','rspq.submit_flush','rspq.wait_visibility'], 'Overlay/command/SP service and drains',
  'Exact overlay sizes/layout, submission/dispatch/full/flush/wait and every SP direction/size/address class.',
  'q6_multiposition_event_plan_v1.json remains NOT_REGISTERABLE; fixture overlay bytes are not compiled code.'),
 (4,['norm.attention','norm.ffn','norm.final','rope.kv','rope.query','kv.read','kv.append_provisional',
     'attention.softmax_context','step.embed','swiglu.shared','swiglu.expert','shared.early',
     'residual.attention','residual.moe'], 'Attention/KV/RoPE/norm/FFN CPU path',
  'Exact INT8-KV/scales, shared-loop state, context-dependent reads, softmax, quantization, nonlinearities and residuals.',
  'A2 has a different timer/layout/graph; Tick instruction libraries are SIM uncalibrated, not value/DMA/coherence oracles.'),
 (5,['engram.hash','sd.issue','sd.complete','engram.extract','engram.gate_residual'], 'Real Engram request/transport/compute',
  'Exact hash/prime/layout binding, cold/warm requests, transport copies, row scales, contention and consumer deadlines.',
  'SOL11 6.674 ms is matched compute evidence, not SD service or additive candidate wall. Short BRAM and full-layer domains differ.'),
 (6,['route.early_norm','route.top1'], 'Causal router readiness and gates',
  'N1 router/gate/tie ABI and N5 actual route trace; previous-token early source must exist before expert request.',
  'A2 P3p router delta +0.108 ms is a paired layout/fence-wait result, not transferable standalone router time.'),
 (7,['input.decode','head.argmax','head.rank_quant'], 'Input rows and complete untied factorized head',
  '272-byte input-row exporter ABI; streamed A and all 64 B blocks; exact logits/argmax and tie/overflow behavior.',
  'Dense vocabulary what-if is a different graph; no certified-skipping or resident-head credit is applied.'),
 (8,['cache.prepare_pi_destination','cache.pi_visibility','cache.prepare_sp'], 'Cache maintenance and visibility',
  'Actual dirty-line state, line range/alias ownership, writeback traffic, sync and layout effects.',
  'The A2 4 KiB code-placement change affected wall time; no exact-candidate cache timing/traffic calibration exists.'),
 (9,['transaction.begin','draft','verify.prefix','repair.suffix','commit.kv','commit.state'], 'Draft/transaction/repair and committed denominator',
  'Real drafter, actual accepted prefix, state copying/eviction and correction convention from N4/N5; ELF/system live terms.',
  'Fixture recurrence agreement is not student acceptance. N1 and N6 do not provide complete candidate bindings.'),
 (10,['render','step.end'], 'Visible output and whole-step receipt',
  'Tokenizer/text/display/VI, every engine drain and wrap-safe Count calibration; sustained real committed outputs.',
  'Fixture writes synthetic IDs to memory only. No PHYS/EMU execution or actual text denominator.'),
 (11,['fixture.source'], 'Initialization/resident provenance and excluded system storage',
  'Pinned resident contents, cold setup and linked sections, tokenizer/framebuffer/stack/heap/telemetry high-water.',
  'Fixture roots are synthetic and initialization is outside steady-step timing; no full candidate memory fit.'),
]
ledger=[]
covered=set()
for rank,kinds,title,missing,evidence in groups:
 for kind in kinds:
  assert kind not in covered
  covered.add(kind)
  if kind not in counts:
   raise AssertionError('ledger contains unused kind '+kind)
  ledger.append(dict(rank_by_decision_impact=rank,event_kind=kind,title=title,
                     event_instances_across_16_exported_graphs=counts[kind],
                     byte_demand_across_exported_graphs=dict(bytes_by_kind[kind]),
                     duration_status='UNPRICED',duration_ticks=None,
                     needed_evidence=missing,domain_boundary=evidence))
assert covered==set(counts),set(counts)-covered
dump(HERE/'unpriced_ledger.json',dict(schema='tensor64.n2.unpriced-ledger.v1',
     labels=['HOST','ANALYTIC','UNCLEAN'],ranking='JUDGMENT, not a measured latency ranking',
     coverage=dict(exported_graphs=len(graphs),event_kinds=len(counts),
                   events=sum(counts.values()),all_event_kinds_covered=True,
                   expanded_micro_nodes_checked=micro_nodes_checked),
     non_event_dependencies=[
       dict(rank=1,name='strict live-memory feasibility',status='UNCHANGED_ADDITIVE_SCENARIO_FAILS',
            required_savings_before_unknown_bytes=369136,source='strict_rdram_candidates.json'),
       dict(rank=1,name='asset map and numerical bindings',status='UNRESOLVED_N1_N6',
            source='consumed_lanes.json'),
       dict(rank=1,name='actual committed text outputs and quality',status='ABSENT',
            denominator=None)],events=ledger))
dump(results/'graph_manifest.json',graph_manifest)
assert example is not None
micro=next(e for e in example['events'] if e['kind']=='matrix.tiled')
dump(results/'microtrace_example.json',dict(parent_event=micro,expanded=list(expand_microtrace(micro)),
     warning='HOST fixture expansion; no physical addresses, values or timing'))
with zipfile.ZipFile(HERE/'graphs.zip','w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for p in graphs:
  z.write(p,'graphs/'+p.name)
 z.write(results/'graph_manifest.json','graph_manifest.json')
 z.write(results/'microtrace_example.json','microtrace_example.json')
rows=[]
for c in summary['cases']:
 if c['mode']=='causal' and c['rejection']=='all':
  rows.append({k:c[k] for k in ['m','context','events','fixture_committed_outputs',
                               'expert_union_count','optimistic_pi_payload_bytes',
                               'fixture_arena_peak_bytes','fixture_sum_live_peak_bytes']} |
              {'executable_pi_bytes':c['bytes_and_work']['pi_cart_to_rdram'],
               'sd_bytes':c['bytes_and_work']['sd_to_rdram'],
               'SP_input_bytes':c['bytes_and_work']['sp_rdram_to_dmem'],
               'SP_output_bytes':c['bytes_and_work']['sp_dmem_to_rdram']})
dump(results/'report_table.json',rows)
print(json.dumps({'covered_event_kinds':len(counts),'graph_events':sum(counts.values()),
                  'graphs':len(graphs),'cases':len(summary['cases']),
                  'adversarial_tests':len(summary['adversarial_tests']),
                  'micro_nodes_checked':micro_nodes_checked,
                  'graph_zip_bytes':(HERE/'graphs.zip').stat().st_size}))
