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
    with torch.inference_mode():
        for _ in range(limit):
            start = max(0, len(ids) - context)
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
            'prompt_clipped': len(ids) - len(generated) > context}


def main():
    p = argparse.ArgumentParser()
    for name in ('panel', 'checkpoint', 'tokenizer', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--seed', type=int, choices=(1996, 1997), required=True)
    p.add_argument('--arm', choices=('12k', '16k'), required=True)
    p.add_argument('--max-rows', type=int)
    a = p.parse_args()
    if sha(a.panel) != PANEL_SHA:
        raise ValueError('panel SHA mismatch')
    tok = t.load_tokenizer(a.tokenizer)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    if ck.get('g2b_replay_tokenizer_sha256') != sha(a.tokenizer):
        raise ValueError('checkpoint/tokenizer binding mismatch')
    model = T64CSHybrid(T64CSConfig(**ck['arch_config']))
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.enable_qat(bool(ck.get('qat_enabled')))
    model.eval()
    del ck
    rows = [json.loads(line) for line in a.panel.read_text(encoding='utf8').splitlines() if line.strip()]
    with a.output.open('x', encoding='utf8') as out:
        for row in rows[:a.max_rows]:
            answer = generate(model, tok, row['prompt'], 'cpu')
            answer.update(prompt_id=row['id'], model_seed=a.seed, arm=a.arm)
            out.write(json.dumps(answer, ensure_ascii=False) + '\n')
            out.flush()


if __name__ == '__main__':
    main()
