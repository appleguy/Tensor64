#!/usr/bin/env python3
"""Greedy native-chat correctness-panel generation from one CE fork."""
import argparse
import json
from pathlib import Path

import torch
from experiments.g2b_sft_design import templates as t
from experiments.g2b_sft_design.g2b_window_replay_binding import sha
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

PANEL_SHA = 'a520ba458087113b78068ed047557da0e91f6557802bf8fd1cd52c1d6bfdb24a'


def generate(model, tok, prompt, device, context=256, limit=96):
    ids = [t.BOS, t.USER, *t.text_ids(tok, prompt), t.EOT, t.ASSISTANT]
    if any(x < len(t.NAMES) for x in ids[2:-2]):
        raise ValueError('prompt contains a control token')
    generated = []
    stop = None
    prompt_len = len(ids)
    evicted = 0
    with torch.inference_mode():
        for _ in range(limit):
            start = max(0, len(ids) - context)
            evicted = max(evicted, min(start, prompt_len))
            left = ([t.PAD] * max(0, 2 - start) + ids[max(0, start - 2):start])[-2:]
            x = torch.tensor([ids[start:]], dtype=torch.long, device=device)
            logits, _ = model(x, left_ctx=torch.tensor([left], dtype=torch.long, device=device))
            token = int(logits[0, -1].argmax().item())
            if token in (t.EOS, t.EOT):
                stop = token
                break
            generated.append(token)
            ids.append(token)
    return {'answer': tok.decode(generated, skip_special_tokens=True),
            'answer_tokens': len(generated), 'stopped_at_eos': stop == t.EOS,
            'stopped_at_eot': stop == t.EOT, 'clipped': stop is None,
            'prompt_clipped': evicted > 0,  # any prompt token slid out of the window at any step, incl. mid-answer
            'prompt_tokens_evicted': evicted,
            'context_clipped': len(ids) > context}


def completed_ids(path, rows, seed, arm):
    """Validate the append log before resuming this arm; never discard bad data."""
    valid = {r['id'] for r in rows}
    seen = set()
    if path.exists():
        with path.open(encoding='utf8') as f:
            for line in f:
                record = json.loads(line)
                if record['model_seed'] == seed and record['arm'] == arm:
                    key = record['prompt_id']
                    if key not in valid or key in seen:
                        raise ValueError('unknown or duplicate prompt id in answer log')
                    seen.add(key)
    return seen


def main():
    p = argparse.ArgumentParser()
    for name in ('panel', 'checkpoint', 'tokenizer', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--seed', type=int, choices=(1996, 1997), required=True)
    p.add_argument('--arm', choices=('12k', '16k'), required=True)
    p.add_argument('--max-rows', type=int)
    p.add_argument('--threads', type=int, default=8, choices=range(1, 9))
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if sha(a.panel) != PANEL_SHA:
        raise ValueError('panel SHA mismatch')
    rows = [json.loads(line) for line in a.panel.read_text(encoding='utf8').splitlines() if line.strip()]
    seen = completed_ids(a.output, rows, a.seed, a.arm)
    tok = t.load_tokenizer(a.tokenizer)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    if ck.get('g2b_replay_tokenizer_sha256') != sha(a.tokenizer):
        raise ValueError('checkpoint/tokenizer binding mismatch')
    model = T64CSHybrid(T64CSConfig(**ck['arch_config']))
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.enable_qat(bool(ck.get('qat_enabled')))
    model.eval()
    del ck
    with a.output.open('a', encoding='utf8') as out:
        for row in rows[:a.max_rows]:
            if row['id'] in seen:
                continue
            answer = generate(model, tok, row['prompt'], 'cpu')
            answer.update(prompt_id=row['id'], model_seed=a.seed, arm=a.arm)
            out.write(json.dumps(answer, ensure_ascii=False) + '\n')
            out.flush()


if __name__ == '__main__':
    main()
