#!/usr/bin/env python3
"""Owner review pack for the b-913l.8 retro run (step 3 of lanes/t64-retro-run/TASK.md).

  sets    --heldout200 F --panel391 F --out DIR      fixed95.jsonl + panel391_ids.jsonl in cond_gap format {id,question,answer}
  answers --ckpt F --export DIR --tokenizer F --gate F --fixed95 F --out DIR
          t75 host sampler (sft_panel.pick, the Python twin of t75_sampler.c: Q6 logits, 130/100/169 ranks, full prompt +
          response seen set, lowest-ID ties) on the exported-G3 integer CPU path of cond_gap_nll_b.py. Caps as the gate:
          gate answer_cap_tokens (64, 96 story), 64 for the other fixed95 items. Prefix recompute, batch padded to its longest row.
  pack    --label S --ckpt-sha S --score DIR --answers DIR --baseline JSON --meta JSON --out answers.md [--nll-out JSON]
  benchmarks (or --benchmarks) --label S --backend g3|hf --out DIR [--ckpt F --export DIR --tokenizer F | --hf-model S --hf-revision S]
          zero-shot ARC-Easy/HellaSwag/PIQA/LAMBADA/BLiMP, fixed 500-item subsets, pinned dataset revisions; see zeroshot_pack.py
  compare --dir NAME=DIR ... [--gain 'B:A' ...] --tokens S --seen S --out compare.md   (runs x branches, earlier reviews)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding='utf8').splitlines() if l.strip()]


def dump(p, rows):
    Path(p).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf8')


def cmd_sets(a):
    h = load(a.heldout200)
    panel = [{'id': f'panel391-{i}', 'question': r['prompt'], 'answer': r['answer'], 'src': 'panel391'}  # heldout200's ids
             for i, r in enumerate(load(a.panel391))]
    fixed = [r for r in h if r['src'] == 'fixed95']
    byid = {r['id']: r for r in panel}
    assert len(fixed) == 95 and len(panel) == 391 and all(
        byid[r['id']]['question'] == r['question'] for r in h if r['src'] == 'panel391')
    a.out.mkdir(parents=True, exist_ok=True)
    dump(a.out / 'fixed95.jsonl', fixed); dump(a.out / 'panel391_ids.jsonl', panel)
    dump(a.out / 'heldout200_ids.jsonl', [{'id': r['id']} for r in h])


def cmd_answers(a):
    import time
    import torch
    torch.set_num_threads(a.threads)
    from codesign.numerics_v1.cuda_qat import linear_batched_fp64_ste
    from codesign.numerics_v1.g3_rope import exported_rope_context
    from codesign.numerics_v1.shared_qat_integration import shared_c_qat
    from experiments.g2b_sft_design.sft_open import SEQ
    from experiments.g2b_sft_design.sft_panel import pick, prompt_ids
    from experiments.g2b_sft_design.templates import EOS, EOT, PAD, load_tokenizer, text_ids
    from experiments.t64_quality.t64cs_hybrid import build_model
    tok = load_tokenizer(a.tokenizer)
    gate = load(a.gate)
    caps = {r['id']: r['answer_cap_tokens'] for r in gate}
    items = [{'id': r['id'], 'set': 'gate', 'question': r['question'], 'reference': r['neutral_reference'],
              'topic': f"{r.get('topic_class', '')}: {r.get('topic', '')}", 'cap': r['answer_cap_tokens']} for r in gate]
    items += [{'id': r['id'], 'set': 'fixed95', 'question': r['question'], 'reference': r['answer'], 'cap': 64}
              for r in load(a.fixed95) if r['id'] not in caps]
    if a.limit:
        items = items[:a.limit]
    prompts = [prompt_ids(tok, [('user', it['question'])]) for it in items]
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model = build_model(ck['arch_config']).to(a.device)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval(); model.enable_qat(True); model.set_qat_scale('q15'); model.moe_dispatch = 'static'
    for blk in model.blocks:
        if blk.experts is not None:
            blk.experts.dispatch_mode = 'static'
    cfg = model.cfg
    left_len = max(2, max(cfg.engram_v2.get('orders', (2, 3))) - 1) if cfg.engram_v2 else 2
    seqs, stop = [list(p) for p in prompts], [None] * len(items)
    t0 = time.time()
    with torch.no_grad(), exported_rope_context(model, a.export), shared_c_qat(
            model, g3_attention=True, g3_ops=True, g3_head=True, g3_engram_epilogue=model.engram is not None, g3_router=True,
            _linear=linear_batched_fp64_ste, _device=a.device.split(':')[0]):
        for step in range(max(it['cap'] for it in items)):
            act = sorted((i for i, s in enumerate(stop) if s is None), key=lambda i: len(seqs[i]))
            if not act:
                break
            for c in range(0, len(act), a.batch):
                idx = act[c:c + a.batch]
                T = max(len(seqs[i]) for i in idx)
                x = torch.tensor([seqs[i] + [PAD] * (T - len(seqs[i])) for i in idx], device=a.device)
                logits = model(x, left_ctx=torch.full((len(idx), left_len), PAD, device=a.device))[0].float()
                for j, i in enumerate(idx):
                    t = pick(logits[j, len(seqs[i]) - 1], set(seqs[i]), 't75')
                    seqs[i].append(t)
                    n = len(seqs[i]) - len(prompts[i])
                    if t in (EOS, EOT):
                        stop[i] = 'eos' if t == EOS else 'eot'
                    elif n >= items[i]['cap'] or len(seqs[i]) >= SEQ:
                        stop[i] = 'cap'
            print(f'step {step + 1}: {len(act)} active, {time.time() - t0:.0f}s', flush=True)
    rows = []
    for it, p, s, st in zip(items, prompts, seqs, stop):
        gen = s[len(p):]
        rows.append({**it, 'answer': tok.decode([t for t in gen if t not in (EOS, EOT)], skip_special_tokens=True).strip(),
                     'n_tokens': len(gen), 'stop': st})
    a.out.mkdir(parents=True, exist_ok=True)
    dump(a.out / 'answers.jsonl', rows)
    (a.out / 'summary.json').write_text(json.dumps({'items': len(rows), 'eos': sum(r['stop'] == 'eos' for r in rows),
                                                    'cap': sum(r['stop'] == 'cap' for r in rows), 'seconds': round(time.time() - t0)}))


def boot(xs, reps=2000, seed=0):  # same estimator as cond_gap_nll_b.py
    rng = random.Random(seed); n = len(xs)
    bs = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return {'mean': sum(xs) / n, 'lo': bs[int(.025 * reps)], 'hi': bs[int(.975 * reps) - 1]}


def nll_table(score):
    """fixed95 / panel391 own-question answer NLL from the cond-gap rows; heldout200 is their 95 + 105 item subset.
    nll: nats per answer token; bpb: bits per UTF-8 byte of the reference answer (tokenizer-independent, for D512/16K vs D640/8K)."""
    rows = {'fixed95': load(score / 'train_rows.jsonl'), 'panel391': load(score / 'heldout_rows.jsonl')}
    sets = score.parent / 'sets'
    nbytes = {r['id']: len(r['answer'].encode('utf8')) for f in ('fixed95.jsonl', 'panel391_ids.jsonl') for r in load(sets / f)}
    h200 = {r['id'] for r in load(sets / 'heldout200_ids.jsonl')}
    rows['heldout200'] = [r for r in rows['fixed95'] + rows['panel391'] if r['id'] in h200]
    out = {}
    for k, rs in rows.items():
        out[k] = {'items': len(rs), 'nll': boot([r['own']['ans_nats'] / r['own']['n'] for r in rs]),
                  'bpb': boot([r['own']['ans_nats'] / math.log(2) / nbytes[r['id']] for r in rs]),
                  'gap_mis': boot([r['mis']['ans_nats'] / r['mis']['n'] - r['own']['ans_nats'] / r['own']['n'] for r in rs]),
                  'eos_nats': sum(r['own']['eos_nats'] for r in rs) / len(rs)}
    return out


def cmd_pack(a):
    nll = nll_table(a.score)
    if a.nll_out:
        Path(a.nll_out).write_text(json.dumps(nll, indent=1))
    base = json.loads(Path(a.baseline).read_text()) if a.baseline and Path(a.baseline).exists() else None
    meta = json.loads(Path(a.meta).read_text())
    rows = load(a.answers / 'answers.jsonl')
    f = lambda x: f"{x['mean']:.3f} [{x['lo']:.2f}, {x['hi']:.2f}]"
    L = [f"# Review pack: {a.label}", '',
         f"- Checkpoint: `{meta['source']}` (sha {meta['source_sha'][:8]}); reviewed model sha {a.ckpt_sha[:8]}.",
         f"- Cooldown: {meta['cooldown']}.",
         '- Answers: t75 sampler (`t75-q6-rep13-full-history-v1`, host twin of t75_sampler.c), exported G3 integer path, '
         'caps 64 tokens (96 for story prompts). "cap" means the answer hit the cap without stopping.',
         '', '## Held-out answer NLL', '',
         'Nats per answer token, lower is better, 95% bootstrap CI. Gap = NLL under a wrong question minus NLL under the '
         'right one; higher means the model uses the question.', '',
         '| set | items | this checkpoint | 81bf07a6 baseline | change | bits/byte (this / base) | gap (this) | EOS nats (this / base) |',
         '|---|---|---|---|---|---|---|---|']
    for k in ('fixed95', 'panel391', 'heldout200'):
        n, b = nll[k], (base or {}).get(k)
        cmp = f"{f(b['nll'])} | {n['nll']['mean'] - b['nll']['mean']:+.3f}" if b else 'n/a | n/a'
        be = f"{b['eos_nats']:.2f}" if b else 'n/a'
        bb = f"{b['bpb']['mean']:.3f}" if b and 'bpb' in b else 'n/a'
        L.append(f"| {k} | {n['items']} | {f(n['nll'])} | {cmp} | {n['bpb']['mean']:.3f} / {bb} | {n['gap_mis']['mean']:.2f} | "
                 f"{n['eos_nats']:.2f} / {be} |")
    eos = sum(r['stop'] == 'eos' for r in rows)
    L += ['', f"Stopped on its own: {eos}/{len(rows)} answers; the rest hit the cap.", '']
    for title, sel in (('The 20 G2-B review prompts', 'gate'), ('fixed95: the other 75 items (the 20 above are fixed95 items too)', 'fixed95')):
        L += [f'## {title}', '']
        for i, r in enumerate((r for r in rows if r['set'] == sel), 1):
            L += [f"### {i}. {r['id']}" + (f" ({r['topic']})" if r.get('topic') else ''), '',
                  f"**Question:** {r['question']}", '', f"**Model:** {r['answer'] or '(empty)'}", '',
                  f"*{r['n_tokens']} tokens, {'stopped' if r['stop'] in ('eos', 'eot') else 'hit the cap'}*", '',
                  f"**Reference:** {r['reference']}", '']
    Path(a.out).write_text('\n'.join(L), encoding='utf8')


def cmd_compare(a):
    """Side-by-side pack over reviewed dirs (runs x branches at one step, plus earlier reviews): held-out answer NLL in bits/byte
    (tokenizer-independent) and nats/token, DCLM-dev bits/byte when DIR/dclm_dev.json exists, every answer per prompt, and
    decision lines: --gain 'B:A' reports heldout200 bits/byte of A minus B (positive = B is better)."""
    runs = []
    for spec in a.dir:
        name, d = spec.split('=', 1); d = Path(d)
        meta = json.loads((d / 'meta.json').read_text())
        dclm = json.loads((d / 'dclm_dev.json').read_text()) if (d / 'dclm_dev.json').exists() else None
        runs.append({'name': name, 'meta': meta, 'nll': nll_table(d / 'score'), 'dclm': dclm,
                     'answers': {r['id']: r for r in load(d / 'answers' / 'answers.jsonl')}})
    by = {r['name']: r for r in runs}
    f = lambda x: f"{x['mean']:.3f} [{x['lo']:.2f}, {x['hi']:.2f}]"
    L = [f"# Side-by-side review at {a.tokens} run tokens", '']
    for r in runs:
        L.append(f"- **{r['name']}**: `{r['meta']['source']}` (sha {r['meta']['source_sha'][:8]}); cooldown {r['meta']['cooldown']}.")
    L += [f"- Tokens seen: {a.seen}", '- Same prompts, scorer (cg_run_b.sh) and t75 sampler for all. Per-token NLL is not comparable '
          'across tokenizers (8K gives ~1.13x the tokens of 16K for the same text); compare **bits per byte**.', '',
          '## Held-out answer bits/byte (lower is better)', '', '| model | fixed95 | panel391 | heldout200 | DCLM-dev | heldout200 nats/token |',
          '|---|---|---|---|---|---|']
    for r in runs:
        n = r['nll']; dc = f"{r['dclm']['bpb']:.3f}" if r['dclm'] else 'n/a'
        L.append(f"| {r['name']} | {f(n['fixed95']['bpb'])} | {f(n['panel391']['bpb'])} | {f(n['heldout200']['bpb'])} | {dc} | "
                 f"{f(n['heldout200']['nll'])} |")
    first = runs[0]['answers']
    for title, sel in (('The 20 G2-B review prompts', 'gate'), ('fixed95: the other 75 items', 'fixed95')):
        L += ['', f'## {title}', '']
        for i, rid in enumerate((k for k, v in first.items() if v['set'] == sel), 1):
            L += [f"### {i}. {rid}", '', f"**Question:** {first[rid]['question']}", '']
            for r in runs:
                x = r['answers'].get(rid, {})
                L += [f"**{r['name']}:** {x.get('answer') or '(empty)'} *({x.get('n_tokens', 0)} tokens, {x.get('stop', 'n/a')})*", '']
            L += [f"**Reference:** {first[rid]['reference']}", '']
    L += ['## Decision', '']
    for g in a.gain:
        b, base = g.split(':', 1)
        if b in by and base in by:
            d = by[base]['nll']['heldout200']['bpb']['mean'] - by[b]['nll']['heldout200']['bpb']['mean']
            L.append(f"- {b} over {base}: {d:+.3f} bits/byte on heldout200 ({'better' if d > 0 else 'not better'}).")
    Path(a.out).write_text('\n'.join(L), encoding='utf8')


def cmd_benchmarks(a):
    sys.path.insert(0, str(Path(__file__).parent))
    import zeroshot_pack
    zeroshot_pack.run(a)


def cmd_benchmarks_doc(a):
    sys.path.insert(0, str(Path(__file__).parent))
    import zeroshot_pack
    zeroshot_pack.doc_rows(a)


def main():
    sys.argv = [('benchmarks' if x == '--benchmarks' else x) for x in sys.argv]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sets'); s.add_argument('--heldout200', type=Path, required=True)
    s.add_argument('--panel391', type=Path, required=True); s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('answers')
    for n in ('ckpt', 'export', 'tokenizer', 'gate', 'fixed95', 'out'):
        s.add_argument('--' + n, type=Path, required=True)
    s.add_argument('--threads', type=int, default=16); s.add_argument('--batch', type=int, default=24)
    s.add_argument('--device', default='cpu')
    s.add_argument('--limit', type=int, default=0)
    s = sub.add_parser('pack')
    for n in ('score', 'answers', 'baseline', 'meta', 'out', 'nll_out'):
        s.add_argument('--' + n.replace('_', '-'), type=Path, required=n not in ('baseline', 'nll_out'))
    s.add_argument('--label', required=True); s.add_argument('--ckpt-sha', required=True)
    s = sub.add_parser('benchmarks')
    s.add_argument('--label', required=True); s.add_argument('--backend', choices=('g3', 'hf'), required=True)
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--ckpt', type=Path); s.add_argument('--export', type=Path); s.add_argument('--tokenizer', type=Path)
    s.add_argument('--hf-model'); s.add_argument('--hf-revision')
    s.add_argument('--tasks', type=lambda v: v.split(','), default='arc_easy,hellaswag,piqa,lambada,blimp'.split(','))
    s.add_argument('--cache', type=Path, default=Path('/Volumes/NVM/AI_Agent_Runtime/tmp/t38/hf'))
    s.add_argument('--threads', type=int, default=16); s.add_argument('--batch', type=int, default=24)
    s.add_argument('--device', default='cpu')
    s.add_argument('--limit', type=int, default=0)
    s = sub.add_parser('benchmarks-doc')
    s.add_argument('--dir', type=Path, required=True); s.add_argument('--doc', type=Path, required=True)
    s.add_argument('--row', action='append', required=True, help="'LABEL=Name' of a result json in --dir; repeat")
    s = sub.add_parser('compare')
    s.add_argument('--dir', action='append', required=True, help="'NAME=DIR' of a review dir; repeat")
    s.add_argument('--gain', action='append', default=[], help="'B:A' decision line, e.g. 'D640 anneal:D640 plain'")
    s.add_argument('--tokens', required=True); s.add_argument('--seen', required=True); s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    {'sets': cmd_sets, 'answers': cmd_answers, 'pack': cmd_pack, 'benchmarks': cmd_benchmarks, 'benchmarks-doc': cmd_benchmarks_doc, 'compare': cmd_compare}[a.cmd](a)


if __name__ == '__main__':
    main()
