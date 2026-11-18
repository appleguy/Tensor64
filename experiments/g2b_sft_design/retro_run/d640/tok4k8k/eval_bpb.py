#!/usr/bin/env python3
"""t-train.33: vocabulary-fair eval for the 4K vs 8K test. Float/QAT teacher-forced answer BPB on fixed95 + panel391, plus clean-ending rate.
answer_bpb = sum(token NLL over answer tokens, EOS excluded) / (utf-8 bytes of answer) / ln2   (bytes, so vocabularies compare)
eos_nll    = NLL of the closing EOS (reported per item mean; not in BPB).  eos_top1 = fraction where argmax at the last answer position is EOS.
clean_end  = greedy decode from the prompt (--gen-max tokens); clean if EOS is emitted before the limit and no 8-gram repeats 3+ times.
Panels: fixed95 (question -> neutral_reference) and panel391 (prompt -> answer) from sealed-holdout-v1 (private).
usage: eval_bpb.py --ckpt CK --tokenizer TOK [--out J] [--limit N] [--gen-max 128] [--smoke]   (--smoke: tiny random model)"""
import argparse, hashlib, json, math, re, sys
from pathlib import Path
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'experiments' / 'g2b_sft_design'))
import templates as T  # noqa: E402

HOLD = Path('/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1')
EOS = T.EOS


FILES = ('fixed95_references.jsonl', 'panel391.jsonl')


def panel_bytes(hold=HOLD):
    return {f: (hold / f).read_bytes() for f in FILES}


def items(hold=HOLD, payloads=None):
    payloads = panel_bytes(hold) if payloads is None else payloads
    out = []
    for file, panel, question, answer in zip(FILES, ('fixed95', 'panel391'),
                                              ('question', 'prompt'), ('neutral_reference', 'answer')):
        for i, line in enumerate(payloads[file].decode('utf-8').split('\n'), 1):
            if line:
                r = json.loads(line)
                out.append((f'{panel}:{i}', panel, r[question], r[answer]))
    return out


def prepare(tok, row, context, gen_max):
    key, panel, q, ans = row
    # T.chat returns input/next-label pairs; a second shift scores t+2
    # and loses the real answer-adjacent EOS logit.
    x, y = T.chat(tok, [('user', q), ('assistant', ans)])
    nb = len(ans.encode('utf-8'))
    first = next(i for i, label in enumerate(y) if label != T.IGNORE)
    gen_prompt = x[:first + 1]
    answer = y[first:-1]
    if (not nb or not answer or y[-1] != EOS or any(t < len(T.NAMES) for t in answer)
            or gen_prompt[-1] != T.ASSISTANT or tok.decode(answer, skip_special_tokens=False) != ans
            or tok.decode(gen_prompt[2:-2], skip_special_tokens=False) != q):
        raise ValueError(f'{key}: incomplete/non-round-trip text or corrupt role/answer/EOS alignment')
    if len(x) > context or len(gen_prompt) + max(0, gen_max - 1) > context:
        raise ValueError(f'{key}: fixed window does not fit complete scoring/generation; no truncation')
    return key, panel, x, y, gen_prompt, nb


def measure(logits, labels):
    y = labels.to(torch.int64)
    nll = F.cross_entropy(logits.float(), y, ignore_index=T.IGNORE, reduction='none')
    body = (y != T.IGNORE) & (y != EOS)
    return {'ans_nll_sum': float(nll[body].sum()), 'ans_tokens': int(body.sum()),
            'eos_nll': float(nll[-1]), 'eos_top1': bool(int(logits[-1].argmax()) == EOS)}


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
    ap.add_argument('--ckpt'); ap.add_argument('--ckpt-sha'); ap.add_argument('--tokenizer', required=True, type=Path); ap.add_argument('--out', type=Path)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--gen-max', type=int, default=128)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=8); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--holdout-dir', type=Path, default=HOLD)
    ap.add_argument('--audit-only', action='store_true', help='validate all paired rows without loading a checkpoint')
    ap.add_argument('--audit-context', type=int, default=512)
    a = ap.parse_args()
    if a.limit < 0 or a.gen_max < 0 or a.audit_context < 1:
        ap.error('limit/gen-max must be nonnegative and audit-context positive')
    if not a.audit_only and not (a.ckpt or a.smoke):
        ap.error('specify --ckpt, --smoke or --audit-only')
    if a.ckpt_sha is not None and (not a.ckpt or a.smoke or a.audit_only
                                   or not re.fullmatch(r'[0-9a-f]{64}', a.ckpt_sha)):
        ap.error('--ckpt-sha requires a trained --ckpt and a lowercase SHA-256 pin')
    torch.set_num_threads(a.threads)
    tok = T.load_tokenizer(a.tokenizer)
    payloads = panel_bytes(a.holdout_dir)
    declared = items(payloads=payloads)
    if a.limit:
        declared = declared[:a.limit]
    if not declared:
        ap.error('empty evaluation panel')
    provenance = {'scoring_abi': 't64-next-label-v2', 'gen_max': a.gen_max,
                  'tokenizer_sha256': hashlib.sha256(a.tokenizer.read_bytes()).hexdigest(),
                  'panel_sha256': {f: hashlib.sha256(data).hexdigest() for f, data in payloads.items()}}
    if a.audit_only:
        checked = [prepare(tok, r, a.audit_context, a.gen_max) for r in declared]
        print(json.dumps(dict(provenance, rows=len(checked), context=a.audit_context,
                              max_input=max(len(r[2]) for r in checked),
                              max_prompt=max(len(r[4]) for r in checked),
                              answer_bytes=sum(r[5] for r in checked)), sort_keys=True))
        return
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    checkpoint_sha = None
    if a.smoke:
        cfg = T64CSConfig(vocab_size=tok.get_vocab_size(), d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=512,
                          n_physical_layers=1, loops=1, shared_ffn_hidden=64, num_experts=2, expert_ffn_hidden=64, top_k=1,
                          use_engram=False, core_resident=False, n_groups=1)
        ck = None
    else:
        with open(a.ckpt, 'rb') as stream:
            if a.ckpt_sha:
                checkpoint_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                if checkpoint_sha != a.ckpt_sha:
                    ap.error('checkpoint differs from independent SHA-256 pin')
                stream.seek(0)
            ck = torch.load(stream, map_location='cpu', weights_only=False)
        cfg = T64CSConfig(**ck['arch_config'])
    if cfg.vocab_size != tok.get_vocab_size():
        sys.exit(f'vocab mismatch: model {cfg.vocab_size} tokenizer {tok.get_vocab_size()}')
    its = [prepare(tok, r, cfg.max_seq_len, a.gen_max) for r in declared]
    apply_qat_bits(4)
    m = T64CSHybrid(cfg).to(a.device)
    m.set_qat_scale('q15'); m.moe_dispatch = 'static'
    for b in m.blocks:
        if b.experts is not None:
            b.experts.dispatch_mode = 'static'
    if ck is not None:
        m.load_state_dict(ck['model_state_dict'], strict=True)
    m.enable_qat(True); m.eval()
    agg = {}
    rows = []
    for key, panel, ids, labels, prompt, nb in its:
        x = torch.tensor([ids], device=a.device); y = torch.tensor(labels, device=a.device)
        logits, _ = m(x)
        d = {'row': key, 'panel': panel, 'bytes': nb, **measure(logits[0], y)}
        if a.gen_max > 0:
            cur = prompt[:]
            ended = False
            for _ in range(a.gen_max):
                lg, _ = m(torch.tensor([cur], device=a.device))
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
        a.out.write_text(json.dumps({**provenance, 'context': cfg.max_seq_len, 'ckpt': a.ckpt,
                                     'tokenizer': str(a.tokenizer), 'checkpoint_sha256': checkpoint_sha,
                                     'evaluation_kind': 'random-smoke' if a.smoke else 'trained',
                                     'summary': res, 'rows': rows}, allow_nan=False))


if __name__ == '__main__':
    main()
