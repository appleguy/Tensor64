#!/usr/bin/env python3
"""Regenerate the streamed-head extension from the saved fit inventories."""
import json
from pathlib import Path
from n64_cost_rows import streamed_head_layout

p = Path(__file__).with_name('VOCAB_SWEEP.json')
doc = json.loads(p.read_text())
base = 783.774520
baseline_pi = doc['latency_model']['rows'][0]['candidate_pi_ms_per_token_estimate']
rows = []
for old in doc['placement']['rows']:
    v = old['vocab']
    if v not in (24576, 32768):
        continue
    r = streamed_head_layout(old['name'], v, old['merges'], old['pool_b'])
    tok = next(x['tok_per_char']['reviewed'] for x in doc['tokenization_rows'] if x['name'] == old['name'])
    delta_head = doc['latency_model']['tick_delta_ms_per_token'][str(v)]
    delta_pi = r['embedding_pi_ms'] + r['detokenization_pi_ms'] + r['head_pi_ms'] - baseline_pi
    r.update(reviewed_tok_per_char=tok, tick_head_delta_ms=delta_head,
             incremental_pi_ms=delta_pi, anchored_ms_per_token=base+delta_head+delta_pi,
             net_ms_saved_per_char=(.215-tok)*base-tok*(delta_head+delta_pi))
    rows.append(r)
doc['placement']['streamed_head_layouts'] = rows
doc['placement']['streamed_head_caveat'] = 'Scoped assets only: no whole-ROM packing, runtime implementation, DMA contention, or student quality certification.'
doc['decision'] = '24k and 32k have strict-tier scoped solver layouts with streamed full heads; vocabulary selection remains open pending student quality and whole-ROM/runtime validation.'
doc['latency_model']['streamed_layout_interpretation'] = 'Full-head PI service is conservatively serialized in addition to the Tick compute delta; overlap, contention, repacking, staging compute and prompt BPE are unknown.'
p.write_text(json.dumps(doc, indent=2)+'\n')
for r in rows:
 print(r['name'],r['rdram_bytes'],r['scoped_cart_bytes'],r['head_b_bytes_per_token'],r['head_requests_per_token'],round(r['head_pi_ms'],3),round(r['incremental_pi_ms'],3),round(r['anchored_ms_per_token'],3),round(r['net_ms_saved_per_char'],3))
