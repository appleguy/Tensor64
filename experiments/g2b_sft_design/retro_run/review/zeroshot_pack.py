"""Standard zero-shot benchmark pack (review_pack.py --benchmarks): ARC-Easy, HellaSwag, PIQA, LAMBADA, BLiMP.

Fixed 500-item subsets (random.Random(SEED+task index) over the full split, sorted) of datasets pinned by HF revision.
Loglikelihood scoring, one forward per choice, batched by length. acc = argmax sum-logprob, acc_norm = argmax sum-logprob / continuation bytes.
LAMBADA: greedy match of every target-word token (lm-eval lambada_openai). BLiMP: the good sentence has the higher sum-logprob.
Every sequence is BOS + ctx + continuation, tokenized separately (continuation keeps its leading space), left-truncated to SEQ.
SE = sqrt(p(1-p)/(n-1)). Backends: g3 (exported-G3 integer CPU path, as cmd_answers) and hf (transformers, CPU).
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

N, SEED = 500, 20261116
DATASETS = {  # task: (repo, revision, file(s))
    'arc_easy': ('allenai/ai2_arc', '210d026faf9955653af8916fad021475a3f00453', 'ARC-Easy/test-00000-of-00001.parquet'),
    'hellaswag': ('Rowan/hellaswag', '218ec52e09a7e7462a5400043bb9a69a41d06b76', 'data/validation-00000-of-00001.parquet'),
    'piqa': ('baber/piqa', '142f6d7367fd9877f0fb3b5734ea6a545f54cdd1', 'piqa_validation.parquet'),  # ybisk/piqa is script-only
    'lambada': ('EleutherAI/lambada_openai', '900124bf3b8235c6daf21033af9948b3f07346c4', 'data/lambada_test.jsonl'),
    'blimp': ('nyu-mll/blimp', '877fba0801ffb7cbd8c39c1ff314a46f053f6036', '*/train-00000-of-00001.parquet'),
}
TASKS = list(DATASETS)


def _fetch(task, cache):
    from huggingface_hub import hf_hub_download
    repo, rev, f = DATASETS[task]
    return hf_hub_download(repo, f, repo_type='dataset', revision=rev, cache_dir=cache)


def _rows(path):
    if str(path).endswith('.jsonl'):
        return [json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip()]
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def _hs_clean(t):  # lm-eval hellaswag preprocess
    t = t.strip().replace(' [title]', '. ')
    t = re.sub(r'\[.*?\]', '', t)
    return t.replace('  ', ' ')


def build(task, cache, limit=0):
    """-> (items, ids). item: {'ctx', 'conts', 'gold'} (mc), {'ctx', 'target'} (lambada), {'ctx': '', 'conts': [good, bad], 'gold': 0} (blimp)."""
    ti = TASKS.index(task)
    if task == 'blimp':
        from huggingface_hub import HfApi
        repo, rev, _ = DATASETS[task]
        files = sorted(f for f in HfApi().list_repo_files(repo, repo_type='dataset', revision=rev) if f.endswith('/train-00000-of-00001.parquet'))
        from huggingface_hub import hf_hub_download
        pool = []
        for f in files:
            for i, r in enumerate(_rows(hf_hub_download(repo, f, repo_type='dataset', revision=rev, cache_dir=cache))):
                pool.append((f.split('/')[0], i, r))
    else:
        pool = [(task, i, r) for i, r in enumerate(_rows(_fetch(task, cache)))]
    pick = sorted(random.Random(SEED + ti).sample(range(len(pool)), min(N, len(pool))))
    if limit:
        pick = pick[:limit]
    items, ids = [], []
    for k in pick:
        cfg, i, r = pool[k]
        ids.append(f'{cfg}:{i}')
        if task == 'arc_easy':
            items.append({'ctx': f"Question: {r['question']}\nAnswer:", 'conts': [' ' + c for c in r['choices']['text']],
                          'gold': r['choices']['label'].index(r['answerKey'])})
        elif task == 'hellaswag':
            ctx = r['ctx_a'] + ' ' + r['ctx_b'].capitalize()
            items.append({'ctx': _hs_clean(r['activity_label'] + ': ' + ctx), 'conts': [' ' + _hs_clean(e) for e in r['endings']],
                          'gold': int(r['label'])})
        elif task == 'piqa':
            items.append({'ctx': f"Question: {r['goal']}\nAnswer:", 'conts': [' ' + r['sol1'], ' ' + r['sol2']], 'gold': int(r['label'])})
        elif task == 'lambada':
            head, last = r['text'].rsplit(' ', 1)
            items.append({'ctx': head, 'target': ' ' + last})
        else:
            items.append({'ctx': '', 'conts': [r['sentence_good'], r['sentence_bad']], 'gold': 0})
    return items, ids


# ---- backends: score(reqs=[(ctx_ids, cont_ids)]) -> [(sum logprob, greedy bool)]

class _Base:
    def score(self, reqs, batch):
        import torch
        order = sorted(range(len(reqs)), key=lambda i: len(reqs[i][0]) + len(reqs[i][1]))
        out = [None] * len(reqs)
        t0 = time.time()
        for c in range(0, len(order), batch):
            idx = order[c:c + batch]
            seqs, spans = [], []
            for i in idx:
                ctx, cont = reqs[i]
                s = (ctx + cont)[-self.seq:]
                spans.append((len(s) - len(cont), len(s)))
                seqs.append(s)
            T = max(map(len, seqs))
            x = torch.tensor([s + [self.pad] * (T - len(s)) for s in seqs])  # right pad; causal so harmless
            try:
                with torch.no_grad():
                    logits = self.logits(x)
            except RuntimeError as e:  # exact router tie (in a pad row) aborts the whole batch: rerun one sequence at a time
                if 'router tie' not in str(e):
                    raise
                self.tie_retries = getattr(self, 'tie_retries', 0) + 1
                with torch.no_grad():
                    logits = torch.zeros(len(seqs), T, self.vocab)
                    for j, s in enumerate(seqs):
                        logits[j, :len(s)] = self._alone(s, spans[j][0])
            for j, i in enumerate(idx):
                a, b = spans[j]
                lp = torch.log_softmax(logits[j, a - 1:b - 1].float(), -1)
                tgt = torch.tensor(seqs[j][a:b])
                out[i] = (lp.gather(1, tgt[:, None]).sum().item(), bool((lp.argmax(-1) == tgt).all()))
            if (c // batch) % 20 == 0:
                print(f'  {c + len(idx)}/{len(reqs)} {time.time() - t0:.0f}s', flush=True)
        return out


class G3(_Base):
    def _alone(self, s, a):
        """One sequence; a real-row router tie drops 1..8 oldest context tokens (keeps BOS and the continuation) and counts it."""
        import torch
        for k in range(9):
            t = s[:1] + s[1 + k:] if k else s
            try:
                lg = self.logits(torch.tensor([t]))[0]
            except RuntimeError as e:
                if 'router tie' not in str(e) or a - k < 2:
                    raise
                continue
            if k:
                self.tie_trimmed = getattr(self, 'tie_trimmed', 0) + 1
                lg = torch.cat([lg[:1].expand(k, -1), lg])  # keep row alignment; the dropped rows are never read
            return lg
        raise RuntimeError('router tie persists after trimming')

    def __init__(self, ckpt, export, tokenizer, threads):
        import torch
        torch.set_num_threads(threads)
        from experiments.g2b_sft_design.sft_open import SEQ
        from experiments.g2b_sft_design.templates import BOS, PAD, load_tokenizer, text_ids
        from experiments.t64_quality.t64cs_hybrid import build_model
        self.tok, self.seq, self.pad, self.bos, self._text_ids = load_tokenizer(tokenizer), SEQ, PAD, BOS, text_ids
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.model = build_model(ck['arch_config'])
        self.model.load_state_dict(ck['model_state_dict'], strict=True)
        m = self.model
        m.eval(); m.enable_qat(True); m.set_qat_scale('q15'); m.moe_dispatch = 'static'
        for blk in m.blocks:
            if blk.experts is not None:
                blk.experts.dispatch_mode = 'static'
        cfg = m.cfg
        self.left = max(2, max(cfg.engram_v2.get('orders', (2, 3))) - 1) if cfg.engram_v2 else 2
        self.export = export
        self.vocab = m.cfg.vocab_size

    def ids(self, text):
        return self._text_ids(self.tok, text) if text else []

    def score(self, reqs, batch):
        from codesign.numerics_v1.cuda_qat import linear_batched_fp64_ste
        from codesign.numerics_v1.g3_rope import exported_rope_context
        from codesign.numerics_v1.shared_qat_integration import shared_c_qat
        m = self.model
        with exported_rope_context(m, self.export), shared_c_qat(
                m, g3_attention=True, g3_ops=True, g3_head=True, g3_engram_epilogue=m.engram is not None, g3_router=True,
                _linear=linear_batched_fp64_ste, _device='cpu'):
            return super().score(reqs, batch)

    def logits(self, x):
        import torch
        return self.model(x, left_ctx=torch.full((x.shape[0], self.left), self.pad))[0]


class HF(_Base):
    def __init__(self, name, revision, threads):
        import torch
        torch.set_num_threads(threads)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, torch_dtype=torch.float32).eval()
        self.seq = 1024
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.bos

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)['input_ids'] if text else []

    def logits(self, x):
        return self.model(input_ids=x).logits


def _se(p, n):
    return math.sqrt(p * (1 - p) / (n - 1)) if n > 1 else float('nan')


def run_task(be, task, items, batch):
    reqs, owner = [], []
    for k, it in enumerate(items):
        ctx = [be.bos] + be.ids(it['ctx'])
        conts = [it['target']] if task == 'lambada' else it['conts']
        for c in conts:
            reqs.append((ctx, be.ids(c)))
            owner.append(k)
    res = be.score(reqs, batch)
    ok, ok_norm, p = [], [], 0
    for k, it in enumerate(items):
        if task == 'lambada':
            ok.append(res[p][1]); p += 1
            continue
        n = len(it['conts'])
        ll = [r[0] for r in res[p:p + n]]
        nb = [max(1, len(c.encode('utf8'))) for c in it['conts']]
        p += n
        ok.append(max(range(n), key=ll.__getitem__) == it['gold'])
        ok_norm.append(max(range(n), key=lambda j: ll[j] / nb[j]) == it['gold'])
    row = {'n': len(items), 'requests': len(reqs), 'acc': sum(ok) / len(ok), 'acc_se': _se(sum(ok) / len(ok), len(ok))}
    if ok_norm and task != 'blimp':
        row.update(acc_norm=sum(ok_norm) / len(ok_norm), acc_norm_se=_se(sum(ok_norm) / len(ok_norm), len(ok_norm)))
    return row


def run(a):
    cache = str(a.cache)
    be = G3(a.ckpt, a.export, a.tokenizer, a.threads) if a.backend == 'g3' else HF(a.hf_model, a.hf_revision, a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'subsets').mkdir(exist_ok=True)
    out = {'label': a.label, 'backend': a.backend, 'n_per_task': N, 'seed': SEED, 'threads': a.threads,
           'datasets': {t: {'repo': DATASETS[t][0], 'revision': DATASETS[t][1]} for t in a.tasks}, 'tasks': {}}
    if a.backend == 'g3':
        out['ckpt'] = str(a.ckpt)
    else:
        out['hf'] = {'model': a.hf_model, 'revision': a.hf_revision}
    for t in a.tasks:
        items, ids = build(t, cache, a.limit)
        (a.out / 'subsets' / f'{t}.json').write_text(json.dumps(ids))
        t0 = time.time()
        out['tasks'][t] = run_task(be, t, items, a.batch)
        out['tasks'][t]['seconds'] = round(time.time() - t0)
        print(a.label, t, out['tasks'][t], flush=True)
    out['router_tie_batch_retries'] = getattr(be, 'tie_retries', 0)
    out['router_tie_trimmed_seqs'] = getattr(be, 'tie_trimmed', 0)
    suffix = f'.limit{a.limit}' if a.limit else ''
    (a.out / f'{a.label}{suffix}.json').write_text(json.dumps(out, indent=1))


NAMES = {'arc_easy': 'ARC-E', 'hellaswag': 'HellaSwag', 'piqa': 'PIQA', 'lambada': 'LAMBADA', 'blimp': 'BLiMP'}
BEGIN, END = '<!-- zeroshot-benchmarks:begin -->', '<!-- zeroshot-benchmarks:end -->'


def doc_rows(a):
    """Rewrite the zero-shot section of the coherence curve doc: one row per --row LABEL=NAME (result json in --dir)."""
    L = [BEGIN, '', '## Zero-shot benchmarks (500-item fixed subsets, acc ± SE, CPU loglikelihood)', '',
         '| Checkpoint | ' + ' | '.join(NAMES.values()) + ' |', '|---|' + '---:|' * len(NAMES)]
    for spec in a.row:
        label, name = spec.split('=', 1)
        t = json.loads((a.dir / f'{label}.json').read_text())['tasks']
        L.append(f'| {name} | ' + ' | '.join(f"{100 * t[k]['acc']:.1f} ± {100 * t[k]['acc_se']:.1f}" for k in NAMES) + ' |')
    L += ['', 'ARC-E/HellaSwag/PIQA: acc (acc_norm in the per-checkpoint json); LAMBADA: greedy last-word match; BLiMP: good>bad sum-logprob. '
          'Chance: ARC-E 25, HellaSwag 25, PIQA 50, LAMBADA 0, BLiMP 50.', '', END]
    p = a.doc
    s = p.read_text(encoding='utf8')
    if BEGIN in s:
        s = s[:s.index(BEGIN)] + '\n'.join(L) + s[s.index(END) + len(END):]
    else:
        s = s.rstrip('\n') + '\n\n' + '\n'.join(L) + '\n'
    p.write_text(s, encoding='utf8')
