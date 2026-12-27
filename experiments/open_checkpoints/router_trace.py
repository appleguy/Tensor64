#!/usr/bin/env python3
"""Replay saved --long token histories (long.json of eval_hf_q98.py) through a Mixtral checkpoint and
save the top-4 expert IDs of every layer at every token, with the logit margin between ranks 4 and 5.

One uncached forward per prompt over prompt_ids + generated ids. `greedy_match` counts generated tokens
that the replay's argmax reproduces (only meaningful for a greedy source run).

  router_trace.py SNAPSHOT_DIR long.json OUT.json
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

snapshot, source, out = sys.argv[1:4]
records = json.load(open(source))
records = records if isinstance(records, list) else records.get('records', records.get('replies'))
model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.float32, local_files_only=True).to('cuda').eval()
k = model.config.num_experts_per_tok
rows = []
for r in records:
    ids, n = r['prompt_ids'] + r['ids'], len(r['prompt_ids'])
    with torch.inference_mode():
        y = model(torch.tensor([ids], device='cuda'), output_router_logits=True, use_cache=False)
    logits = torch.stack(y.router_logits, dim=1)                     # tokens x layers x experts
    value, index = logits.topk(k + 1, dim=-1)
    margin = value[..., k - 1] - value[..., k]
    match = int((y.logits[0, n - 1:-1].argmax(-1).cpu() == torch.tensor(r['ids'])).sum())
    rows.append(dict(id=r['id'], mode=r['mode'], prompt_tokens=n, generated_tokens=len(r['ids']), token_ids=ids,
                     top4=index[..., :k].tolist(), margin_4_5=[[round(v, 5) for v in row] for row in margin.tolist()],
                     greedy_match=match))
    print(r['id'], len(ids), 'greedy_match', match, '/', len(r['ids']))
json.dump(dict(snapshot=snapshot, source=source, axes='top4[token][layer][rank]; token < prompt_tokens is prompt',
               layers=len(y.router_logits), experts=model.config.num_local_experts, records=rows), open(out, 'w'))
