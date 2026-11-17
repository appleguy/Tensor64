#!/usr/bin/env python3
"""Quantization-aware training of Monad by self-distillation (b-5fbif.8). Host only (Mac MPS or CPU).

  qat_selfdistill.py --sets DIR --out DIR --fmt t_g64 [--steps 600] [--device mps]

Teacher = frozen FP32 Monad. Data = teacher samples (temperature 0.8) from panel391 questions that are NOT in heldout200,
in both the Question/Answer prompt and the chat template (so neither the heldout200 items nor the 30 PC-study prompts
are trained on), plus those items' reference answers. Student = every body linear fake-quantized to FMT with a
straight-through estimator on the rounding and learnable group scales (LSQ-style), initialized from the GPTQ codes
in OUT/qcache. Loss = token KL(teacher || student) over every position. The LM head/embedding stays W8 LPV row (GPTQ).
Output: OUT/qat/<fmt>/qweights.pt = {linear name: rsp_numerics.QWeight} with scales rounded to the format's scale codes,
loadable by n64_sweep.py with q=file:<path>.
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
sys.path.insert(0, str(HERE.parents[0] / 'g2b_sft_design/retro_run/review'))
import rsp_numerics as R  # noqa: E402
from tiny_published_score import load, prompt_ids  # noqa: E402

MODEL = 'PleIAs/Monad'


class QATLinear(torch.nn.Module):
    def __init__(self, w: torch.Tensor, qw: R.QWeight):
        super().__init__()
        self.f, self.gs = qw.fmt, qw.gs
        self.w = torch.nn.Parameter(w.float().clone())
        self.logs = torch.nn.Parameter(torch.log(qw.scale.float().clamp_min(1e-10)))  # [N,G,1]
        self.register_buffer('lv', qw.fmt.lv.float())
        self.register_buffer('mid', ((qw.fmt.lv[1:] + qw.fmt.lv[:-1]) / 2).float())

    def qweight(self):
        n, k = self.w.shape
        s = self.logs.exp()
        x = (self.w.view(n, k // self.gs, self.gs) / s).clamp(float(self.lv[0]), float(self.lv[-1]))
        q = self.lv[torch.bucketize(x.detach().contiguous(), self.mid, right=True)]
        return ((x + (q - x).detach()) * s).view(n, k)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.qweight())

    def export(self) -> R.QWeight:
        with torch.no_grad():
            n, k = self.w.shape
            wg = self.w.detach().double().cpu().view(n, k // self.gs, self.gs)
            s, base, scode = R.round_scales(self.logs.detach().double().cpu().exp(), self.f)
            codes = R.nearest(wg / s, self.f.lv)
            return R.QWeight(self.f, codes.view(n, k), s, base, scode, self.gs)


def body_linears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not n.endswith('lm_head')]


@torch.no_grad()
def make_data(teacher, tok, questions, answers, dev, path: Path, max_new=160, bs=24):
    if path.exists():
        return json.loads(path.read_text())
    seqs = []
    stop = tok.convert_tokens_to_ids('<|im_end|>')
    prompts = []
    for q in questions:
        prompts.append(prompt_ids(tok, q))
        prompts.append(tok(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False)['input_ids'])
    torch.manual_seed(0)
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        L = max(map(len, batch))
        ids = torch.tensor([[stop] * (L - len(p)) + p for p in batch], device=dev)
        am = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in batch], device=dev)
        out = teacher.generate(input_ids=ids, attention_mask=am, max_new_tokens=max_new, do_sample=True, temperature=0.8,
                               top_p=0.95, pad_token_id=stop, eos_token_id=stop)
        for j, p in enumerate(batch):
            gen = out[j, L:].tolist()
            if stop in gen:
                gen = gen[:gen.index(stop) + 1]
            seqs.append(p + gen)
        print('gen', i + len(batch), '/', len(prompts), flush=True)
    for q, a in zip(questions, answers):
        seqs.append((prompt_ids(tok, q) + tok(' ' + a, add_special_tokens=False)['input_ids'])[:256])
    path.write_text(json.dumps(seqs))
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fmt', required=True); ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--bs', type=int, default=8); ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--lr-scale', type=float, default=1e-3); ap.add_argument('--device', default='mps')
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--init', default='gptq')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    panel = {r['id']: r for r in load(a.sets / 'panel391_ids.jsonl')}
    held = {r['id'] for r in load(a.sets / 'heldout200_ids.jsonl')}
    tr = [r for k, r in panel.items() if k not in held]
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval().to(dev)
    seqs = make_data(teacher, tok, [r['question'] for r in tr], [r['answer'] for r in tr], dev, a.out / 'qat_data.json')
    print('sequences', len(seqs), 'tokens', sum(map(len, seqs)), flush=True)
    student = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    head = torch.load(a.out / 'qcache' / f'w8_lpv_row.gptq.lm_head.pt', weights_only=False)
    student.get_input_embeddings().weight.data = head.dequant().float().clone()
    qls = {}
    hs = None
    for n, m in body_linears(student):
        cp = a.out / 'qcache' / f'{a.fmt}.{a.init}.{n}.pt'
        if cp.exists():
            qw = torch.load(cp, weights_only=False)
        else:  # same GPTQ as n64_sweep.py (shared Hessians); cached atomically for the sweep to reuse
            hs = hs if hs is not None else torch.load(a.out / 'hessians.pt')
            qw = R.quantize_gptq(m.weight.data, hs[n].double(), R.FORMATS[a.fmt]) if a.init == 'gptq' else R.quantize_rtn(m.weight.data, R.FORMATS[a.fmt])
            tmp = cp.with_suffix(f'.tmp{id(qw)}'); torch.save(qw, tmp); tmp.replace(cp)
        ql = QATLinear(m.weight.data, qw)
        parent = student.get_submodule(n.rsplit('.', 1)[0])
        setattr(parent, n.rsplit('.', 1)[1], ql)
        qls[n] = ql
    for p in student.parameters():
        p.requires_grad_(False)
    for ql in qls.values():
        ql.w.requires_grad_(True); ql.logs.requires_grad_(True)
    student.to(dev).train()
    opt = torch.optim.AdamW([{'params': [q.w for q in qls.values()], 'lr': a.lr, 'weight_decay': 0.0},
                             {'params': [q.logs for q in qls.values()], 'lr': a.lr_scale, 'weight_decay': 0.0}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    rng = random.Random(0)
    stop = tok.convert_tokens_to_ids('<|im_end|>')
    log = []
    t0 = time.time()
    for step in range(a.steps):
        batch = rng.sample(seqs, a.bs)
        L = max(map(len, batch))
        ids = torch.tensor([s + [stop] * (L - len(s)) for s in batch], device=dev)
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
    od = a.out / 'qat' / a.fmt
    od.mkdir(parents=True, exist_ok=True)
    student.cpu()
    torch.save({n: q.export() for n, q in qls.items()}, od / 'qweights.pt')
    (od / 'train_log.json').write_text(json.dumps({'args': {k: str(v) for k, v in vars(a).items()}, 'kl': log,
                                                   'sequences': len(seqs), 'seconds': time.time() - t0}))
    print('saved', od / 'qweights.pt', flush=True)


if __name__ == '__main__':
    main()
