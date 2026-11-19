#!/usr/bin/env python3
"""STE/LSQ self-distillation QAT of Falcon-H1-Tiny-90M-Instruct (b-5fbif.23). CUDA (flux 3090).

  falcon_qat.py --sets DIR --cache DIR --out DIR --name NAME (--fmt w6_g32 | --plan plan.json) [--steps 1500]

Twin of qat_selfdistill.py. Teacher = frozen FP32 Falcon. Data = teacher samples (T=0.8, chat template) from panel391
questions NOT in heldout200, plus those items' reference answers; training windows are random <=64-token crops, the
same left-truncated windows falcon_n64.py scores at ctx64. Student = every body linear fake-quantized (STE on rounding,
learnable log group scales), initialized from GPTQ codes (CACHE/qcache, else GPTQ from CACHE/hessians.pt, cached in
OUT/qcache). The tied embedding/lm_head stays W8 row GPTQ. Loss = token KL(teacher||student).
Plan JSON = falcon_n64 plan ({"layer.type": fmt, "type": fmt, "default": fmt}).
Output OUT/qat/NAME/qweights.pt = {linear name: QWeight}; load with falcon_n64.py q=file:<path>.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'g2b_sft_design/retro_run/review'))
import rsp_numerics as R  # noqa: E402
from falcon_n64 import MODEL, fmt_for, linears, stops_of  # noqa: E402
from qat_selfdistill import QATLinear  # noqa: E402
from tiny_published_score import load, prompt_ids  # noqa: E402

CTX = 64
REPEAT = 4  # teacher samples per prompt


@torch.no_grad()
def make_data(teacher, tok, questions, answers, dev, path: Path, max_new=128, bs=64):
    if path.exists():
        return json.loads(path.read_text())
    stops = stops_of(tok)
    pad = stops[0]
    prompts = [prompt_ids(tok, q) for q in questions] * REPEAT
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    seqs = []
    torch.manual_seed(0)
    for i in range(0, len(order), bs):
        batch = [prompts[j] for j in order[i:i + bs]]
        L = max(map(len, batch))
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in batch], device=dev)
        am = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in batch], device=dev)
        out = teacher.generate(input_ids=ids, attention_mask=am, max_new_tokens=max_new, do_sample=True, temperature=0.8,
                               top_p=0.95, pad_token_id=pad, eos_token_id=stops)
        for j, p in enumerate(batch):
            gen = out[j, L:].tolist()
            for k, t in enumerate(gen):
                if t in stops:
                    gen = gen[:k + 1]
                    break
            seqs.append(p + gen)
        print('gen', min(i + bs, len(order)), '/', len(order), flush=True)
    for q, a in zip(questions, answers):
        seqs.append((prompt_ids(tok, q) + tok(a, add_special_tokens=False)['input_ids'])[:256])
    path.write_text(json.dumps(seqs))
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=Path, required=True); ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--fmt', default=None); ap.add_argument('--plan', type=Path, default=None)
    ap.add_argument('--steps', type=int, default=1500); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--lr-scale', type=float, default=1e-3)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--init', default='gptq')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    assert a.fmt or a.plan
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    panel = {r['id']: r for r in load(a.sets / 'panel391_ids.jsonl')}
    held = {r['id'] for r in load(a.sets / 'heldout200_ids.jsonl')}
    tr = [r for k, r in panel.items() if k not in held]
    a.out.mkdir(parents=True, exist_ok=True)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval().to(dev)
    seqs = make_data(teacher, tok, [r['question'] for r in tr], [r['answer'] for r in tr], dev, a.out / 'qat_data.json')
    print('sequences', len(seqs), 'tokens', sum(map(len, seqs)), flush=True)
    student = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    plan = json.loads(a.plan.read_text()) if a.plan else None
    qc, oc = a.cache / 'qcache', a.out / 'qcache'
    oc.mkdir(exist_ok=True)
    hs = None

    def getq(n, f, w):
        nonlocal hs
        for d in (qc, oc):
            if (d / f'{f}.{a.init}.{n}.pt').exists():
                return torch.load(d / f'{f}.{a.init}.{n}.pt', weights_only=False)
        hs = hs if hs is not None else torch.load(a.cache / 'hessians.pt')
        qw = R.quantize_gptq(w, hs[n].double(), R.FORMATS[f]) if a.init == 'gptq' else R.quantize_rtn(w, R.FORMATS[f])
        tmp = oc / f'{f}.{a.init}.{n}.tmp'; torch.save(qw, tmp); tmp.replace(oc / f'{f}.{a.init}.{n}.pt')
        return qw

    head = getq('lm_head', 'w8_lpv_row', student.lm_head.weight.data)
    student.get_input_embeddings().weight.data = head.dequant().float().clone()  # tied
    qls = {}
    for n, m in linears(student):
        f = fmt_for({'fmt': a.fmt}, plan, n)
        ql = QATLinear(m.weight.data, getq(n, f, m.weight.data))
        parent = student.get_submodule(n.rsplit('.', 1)[0])
        setattr(parent, n.rsplit('.', 1)[1], ql)
        qls[n] = ql
    print('linears', len(qls), flush=True)
    for p in student.parameters():
        p.requires_grad_(False)
    for ql in qls.values():
        ql.w.requires_grad_(True); ql.logs.requires_grad_(True)
    student.to(dev).train()
    opt = torch.optim.AdamW([{'params': [q.w for q in qls.values()], 'lr': a.lr, 'weight_decay': 0.0},
                             {'params': [q.logs for q in qls.values()], 'lr': a.lr_scale, 'weight_decay': 0.0}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    rng = random.Random(a.seed)
    pad = stops_of(tok)[0]
    log = []
    t0 = time.time()
    for step in range(a.steps):
        batch = []
        for s in rng.sample(seqs, a.bs):  # random <=64-token window (ctx64 left-truncation)
            e = rng.randint(min(len(s), 8), len(s))
            batch.append(s[max(0, e - CTX):e])
        L = max(map(len, batch))
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in batch], device=dev)
        mask = torch.tensor([[1.0] * len(s) + [0.0] * (L - len(s)) for s in batch], device=dev)
        with torch.no_grad():
            tl = torch.log_softmax(teacher(ids, attention_mask=mask.long()).logits.float(), -1)
        sl = torch.log_softmax(student(ids, attention_mask=mask.long()).logits.float(), -1)
        kl = ((tl.exp() * (tl - sl)).sum(-1) * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        kl.backward()
        torch.nn.utils.clip_grad_norm_([q.w for q in qls.values()], 1.0)
        opt.step(); sched.step()
        log.append(float(kl))
        if step % 20 == 0 or step == a.steps - 1:
            print(f'step {step} kl {sum(log[-20:]) / len(log[-20:]):.4f} {time.time() - t0:.0f}s', flush=True)
    od = a.out / 'qat' / a.name
    od.mkdir(parents=True, exist_ok=True)
    student.cpu()
    torch.save({n: q.export() for n, q in qls.items()}, od / 'qweights.pt')
    (od / 'train_log.json').write_text(json.dumps({'args': {k: str(v) for k, v in vars(a).items()}, 'kl': log,
                                                   'sequences': len(seqs), 'seconds': time.time() - t0}))
    print('saved', od / 'qweights.pt', flush=True)


if __name__ == '__main__':
    main()
