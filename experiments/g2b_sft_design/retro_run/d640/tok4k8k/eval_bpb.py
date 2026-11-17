#!/usr/bin/env python3
"""t-train.33: vocabulary-fair eval for the 4K vs 8K test. Float/QAT teacher-forced answer BPB on fixed95 + panel391, plus clean-ending rate.
answer_bpb = sum(token NLL over answer tokens, EOS excluded) / (utf-8 bytes of answer) / ln2   (bytes, so vocabularies compare)
eos_nll    = NLL of the closing EOS (reported per item mean; not in BPB).  eos_top1 = fraction where argmax at the last answer position is EOS.
clean_end  = greedy decode from the prompt (--gen-max tokens); clean if EOS is emitted before the limit and no 8-gram repeats 3+ times.
Panels: fixed95 (question -> neutral_reference) and panel391 (prompt -> answer) from sealed-holdout-v1 (private).
usage: eval_bpb.py --ckpt CK --tokenizer TOK [--out J] [--limit N] [--gen-max 128] [--smoke]   (--smoke: tiny random model)"""
import argparse, json, math, sys
from pathlib import Path
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'experiments' / 'g2b_sft_design'))
import templates as T  # noqa: E402

HOLD = Path('/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1')
EOS = T.EOS


def items():
    out = []
    for l in open(HOLD / 'fixed95_references.jsonl'):
        r = json.loads(l); out.append(('fixed95', r['question'], r['neutral_reference']))
    for l in open(HOLD / 'panel391.jsonl'):
        r = json.loads(l); out.append(('panel391', r['prompt'], r['answer']))
    return out


def repeats(ids, n=8, k=3):
    seen = {}
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i:i + n]); seen[g] = seen.get(g, 0) + 1
        if seen[g] >= k:
            return True
    return False


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt'); ap.add_argument('--tokenizer', required=True, type=Path); ap.add_argument('--out', type=Path)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--gen-max', type=int, default=128)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=8); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    tok = T.load_tokenizer(a.tokenizer)
    if a.smoke:
        cfg = T64CSConfig(vocab_size=tok.get_vocab_size(), d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=512,
                          n_physical_layers=1, loops=1, shared_ffn_hidden=64, num_experts=2, expert_ffn_hidden=64, top_k=1,
                          use_engram=False, core_resident=False, n_groups=1)
        ck = None
    else:
        ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
        cfg = T64CSConfig(**ck['arch_config'])
    if cfg.vocab_size != tok.get_vocab_size():
        sys.exit(f'vocab mismatch: model {cfg.vocab_size} tokenizer {tok.get_vocab_size()}')
    apply_qat_bits(4)
    m = T64CSHybrid(cfg).to(a.device)
    m.set_qat_scale('q15'); m.moe_dispatch = 'static'
    for b in m.blocks:
        if b.experts is not None:
            b.experts.dispatch_mode = 'static'
    if ck is not None:
        m.load_state_dict(ck['model_state_dict'], strict=True)
    m.enable_qat(True); m.eval()
    its = items()[:a.limit] if a.limit else items()
    agg = {}
    rows = []
    for panel, q, ans in its:
        ids, labels = T.chat(tok, [('user', q), ('assistant', ans)])
        if len(ids) > cfg.max_seq_len:
            ids, labels = ids[:cfg.max_seq_len], labels[:cfg.max_seq_len]
        x = torch.tensor([ids[:-1]], device=a.device); y = torch.tensor([labels[1:]], device=a.device)
        logits, _ = m(x)
        nll = F.cross_entropy(logits[0].float(), y[0], ignore_index=-100, reduction='none')
        lab = (y[0] != -100)
        eos_pos = lab & (y[0] == EOS)
        body = lab & ~eos_pos
        nb = len(ans.encode('utf-8'))
        last = int(torch.nonzero(lab).max())
        d = {'panel': panel, 'bytes': nb, 'ans_nll_sum': float(nll[body].sum()), 'ans_tokens': int(body.sum()),
             'eos_nll': float(nll[eos_pos].sum()) if eos_pos.any() else float('nan'),
             'eos_top1': bool(eos_pos.any() and int(logits[0, last].argmax()) == EOS)}
        if a.gen_max > 0:
            pi, _ = T.chat(tok, [('user', q), ('assistant', 'x')])
            prompt = pi[:pi.index(T.ASSISTANT) + 1]
            cur = prompt[:]
            ended = False
            for _ in range(a.gen_max):
                lg, _ = m(torch.tensor([cur[-cfg.max_seq_len:]], device=a.device))
                nxt = int(lg[0, -1].argmax()); cur.append(nxt)
                if nxt == EOS:
                    ended = True; break
            gen = cur[len(prompt):]
            d['clean_end'] = bool(ended and not repeats(gen))
        rows.append(d)
        for k in (panel, 'all'):
            g = agg.setdefault(k, {'n': 0, 'bytes': 0, 'nll': 0.0, 'tok': 0, 'eos_nll': 0.0, 'eos_top1': 0, 'clean': 0})
            g['n'] += 1; g['bytes'] += nb; g['nll'] += d['ans_nll_sum']; g['tok'] += d['ans_tokens']
            g['eos_nll'] += d['eos_nll']; g['eos_top1'] += d['eos_top1']; g['clean'] += d.get('clean_end', 0)
    res = {k: {'n': g['n'], 'answer_bpb': g['nll'] / g['bytes'] / math.log(2), 'tokens_per_byte': g['tok'] / g['bytes'],
               'eos_nll': g['eos_nll'] / g['n'], 'eos_top1': g['eos_top1'] / g['n'],
               'clean_end_rate': (g['clean'] / g['n']) if a.gen_max > 0 else None} for k, g in agg.items()}
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps({'ckpt': a.ckpt, 'tokenizer': str(a.tokenizer), 'summary': res, 'rows': rows}))


if __name__ == '__main__':
    main()
