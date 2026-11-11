#!/usr/bin/env python3
"""Build a disjoint E3 reference panel, score it, and compare matched seeds."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_rows(kept, order):
    trained = {(r[0], r[1]) for r in order}
    keys = {(r['candidate_id'], r['candidate_sha256']) for r in kept}
    if len(trained) != 1589 or not trained <= keys:
        raise ValueError('unexpected training membership')
    def prompt(row):
        turns = row['messages']
        if len(turns) < 2 or turns[-2]['role'] != 'user' or turns[-1]['role'] != 'assistant':
            raise ValueError('expected final user and assistant turn')
        return turns[-2]['content']
    training_prompts = {prompt(r) for r in kept if (r['candidate_id'], r['candidate_sha256']) in trained}
    rows = []
    for r in kept:
        if len(r['messages']) != 2 or (r['candidate_id'], r['candidate_sha256']) in trained or prompt(r) in training_prompts:
            continue
        answer = r['messages'][-1]['content']
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError('empty answer')
        rows.append({'prompt': prompt(r), 'answer': answer})
    if not rows:
        raise ValueError('empty panel')
    return rows


def compare(docs):
    import numpy as np
    if any(d['diagnostic_partial'] for d in docs) or len({d['panel_sha256'] for d in docs}) != 1:
        raise ValueError('partial or mismatched panel')
    sizes = [[r['bytes'] for r in d['per_prompt']] for d in docs]
    if not sizes[0] or any(s != sizes[0] for s in sizes):
        raise ValueError('paired answer bytes differ')
    b = np.array(sizes[0]); nll = np.array([[r['nll_nats'] for r in d['per_prompt']] for d in docs])
    delta = (nll[2:] - nll[:2]).sum(axis=1) / (math.log(2) * b.sum())
    return {'seed_1996_c16_minus_p16_bpb': float(delta[0]), 'seed_1997_c16_minus_p16_bpb': float(delta[1]), 'mean_c16_minus_p16_bpb': float(delta.mean()), 'note': 'Two seeds do not establish statistical significance.'}


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='cmd', required=True)
    build = sub.add_parser('panel')
    for n in ('kept', 'order', 'out'): build.add_argument('--'+n, type=Path, required=True)
    score = sub.add_parser('score')
    for n in ('panel', 'checkpoint', 'tokenizer', 'out', 'profile'): score.add_argument('--'+n, type=Path, required=True)
    score.add_argument('--panel-sha256', required=True)
    comp = sub.add_parser('compare')
    for n in ('p16-1996', 'p16-1997', 'c16-1996', 'c16-1997', 'out'): comp.add_argument('--'+n, type=Path, required=True)
    a = p.parse_args()
    if a.cmd == 'panel':
        if digest(a.kept) != 'f3d14657583c5ca6028a4629a0854b9c9fa306634bc59b7fc55e5756cc6b1491': raise ValueError('kept hash mismatch')
        rows = panel_rows(read(a.kept), read(a.order))
        with a.out.open('x', encoding='utf-8', newline='\n') as f:
            for row in rows: f.write(json.dumps(row, ensure_ascii=False)+'\n')
        print(json.dumps({'rows':len(rows), 'sha256':digest(a.out), 'source':'held-out reference answers; training prompts excluded'})); return
    if a.cmd == 'compare':
        result = compare([json.loads(x.read_text(encoding='utf-8')) for x in (a.p16_1996,a.p16_1997,a.c16_1996,a.c16_1997)])
        a.out.write_text(json.dumps(result, indent=2), encoding='utf-8'); print(json.dumps(result)); return
    import torch
    from experiments.g2b_sft_design.templates import load_tokenizer
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    from experiments.teacher_transfer_v1.tokenizer_choice_v1.score_answer_bpb import score_row
    if digest(a.panel) != a.panel_sha256: raise ValueError('panel hash mismatch')
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    if ck.get('g2b_replay_tokenizer_sha256') != digest(a.tokenizer): raise ValueError('checkpoint/tokenizer binding mismatch')
    model = T64CSHybrid(T64CSConfig(**ck['arch_config'])); model.load_state_dict(ck['model_state_dict'], strict=True)
    model.enable_qat(bool(ck.get('qat_enabled'))); model.to('cuda').eval(); del ck
    model = torch.compile(model)
    tok = load_tokenizer(a.tokenizer); rows = read(a.panel); scored = []
    for i, row in enumerate(rows):
        if i == 20:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True, with_flops=True) as prof:
                item = score_row(model, tok, row, 'cuda')
            prof.export_chrome_trace(str(a.profile))
        else: item = score_row(model, tok, row, 'cuda')
        item['index'] = i; scored.append(item)
    n = sum(x['bytes'] for x in scored); nll = sum(x['nll_nats'] for x in scored)
    result = {'panel_sha256':a.panel_sha256,'tokenizer_sha256':digest(a.tokenizer),'checkpoint_sha256':digest(a.checkpoint),'rows':len(scored),'diagnostic_partial':False,'answer_bytes':n,'answer_nll_nats':nll,'answer_bpb':nll/math.log(2)/n,'clipped_prompts':sum(x['prompt_clipped'] for x in scored),'per_prompt':scored}
    with a.out.open('x', encoding='utf-8') as f: json.dump(result,f,indent=2)
    print(json.dumps({'answer_bpb':result['answer_bpb'], 'rows':len(scored)}))

if __name__ == '__main__': main()
