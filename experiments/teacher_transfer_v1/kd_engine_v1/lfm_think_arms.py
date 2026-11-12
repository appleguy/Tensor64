#!/usr/bin/env python3
"""LFM2.5 thinking arms for the b-tox 391-answer panel (plan: LFM_THINK_PLAN.md).

LFM2.5 has no thinking-off switch, so it is scored after its own thinking. Three subcommands:
  gen    server-side: greedy-generate the model's native think block per unique panel prompt (llama-server /completion).
  build  write a messages panel whose assistant turn is  <think block> + reference answer  (score with
         nemotron_single_reference.py --chat-template-check generic, no --answer-panel: targets are answer_and_eot).
  split  from the scored answer-heads.json split each window at the first </think> token into
         think NLL, answer-after-think NLL (reference answer tokens, EOT excluded) and answer BPB over reference bytes.
Arm (a) answer after own thinking = split['answer_*']; arm (b) think+answer = split['think_nll'] + split['answer_nll'].
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

PANEL_SHA = '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1'
END = '</think>'


def post(base, path, body, timeout=3600):
    req = Request(base + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        return json.load(r)


def cut_think(raw, prompt_tail=''):
    """Return the think block (with tags) from a raw completion, or None if it never closed."""
    if END not in raw:
        return None
    block = raw[:raw.index(END) + len(END)]
    if '<think>' not in block:
        block = '<think>' + block
    return block


def gen(args):
    import hashlib
    data = Path(args.panel).read_bytes()
    if hashlib.sha256(data).hexdigest() != PANEL_SHA:
        raise ValueError('panel SHA mismatch')
    prompts = sorted({json.loads(l)['prompt'] for l in data.decode('utf8').splitlines() if l.strip()})
    base = 'http://127.0.0.1:%d' % args.port
    with open(args.out, 'x', encoding='utf8') as f:
        for i, prompt in enumerate(prompts):
            tmpl = post(base, '/apply-template', {'messages': [{'role': 'user', 'content': prompt}], 'add_generation_prompt': True})['prompt']
            t0 = time.time()
            r = post(base, '/completion', {'prompt': tmpl, 'temperature': 0, 'n_predict': args.max_tokens, 'cache_prompt': False})
            raw = r['content']
            row = {'prompt': prompt, 'think': cut_think(raw), 'gen_tokens': r.get('tokens_predicted'),
                   'template_tail': tmpl[-40:], 'truncated': END not in raw, 'seconds': round(time.time() - t0, 1)}
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            print(i + 1, len(prompts), row['gen_tokens'], row['truncated'], flush=True)


def build(args):
    traces = {}
    for line in Path(args.traces).read_text(encoding='utf8').splitlines():
        if line.strip():
            t = json.loads(line)
            traces[t['prompt']] = t
    rows, skipped = [], 0
    for line in Path(args.panel).read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        t = traces.get(r['prompt'])
        if not t or not t['think']:
            skipped += 1  # unclosed think: no complete arm-(a)/(b) window; reported, never padded
            continue
        rows.append({'prompt': r['prompt'], 'answer': r['answer'],
                     'messages': [{'role': 'user', 'content': r['prompt']},
                                  {'role': 'assistant', 'content': t['think'] + r['answer']}]})
    with open(args.out, 'x', encoding='utf8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('wrote %d rows, skipped %d (think never closed)' % (len(rows), skipped))


def split(args):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    end_ids = tok.encode(END, add_special_tokens=False).ids
    if len(end_ids) != 1:
        raise ValueError('%s is not a single token in this tokenizer (%s)' % (END, end_ids))
    end_id = end_ids[0]
    heads = json.loads(Path(args.heads).read_text(encoding='utf8'))
    rows = [json.loads(l) for l in Path(args.panel).read_text(encoding='utf8').splitlines() if l.strip()]
    if len(rows) != len(heads['windows']):
        raise ValueError('window count mismatch')
    out, think_nll, ans_nll, ans_bytes, think_tok, ans_tok = [], 0.0, 0.0, 0, 0, 0
    for row, w in zip(rows, heads['windows']):
        h = w['heads']
        ids = [x['token_id'] for x in h]
        if end_id not in ids:
            raise ValueError('no %s token in window %d (template may strip history think)' % (END, w['window']))
        k = ids.index(end_id) + 1  # think tokens include the closing tag
        body = h[k:-1] if len(h) > k + 1 else h[k:]  # drop the trailing EOT target
        t = -math.fsum(x['observed_logp'] for x in h[:k])
        a = -math.fsum(x['observed_logp'] for x in body)
        nb = len(row['answer'].encode('utf8'))
        out.append({'index': w['window'], 'think_tokens': k, 'answer_tokens': len(body), 'think_nll': t, 'answer_nll': a, 'answer_bpb': a / math.log(2) / nb})
        think_nll += t; ans_nll += a; ans_bytes += nb; think_tok += k; ans_tok += len(body)
    ks = sorted(r['think_tokens'] for r in out)
    q = lambda p: ks[min(len(ks) - 1, int(p * len(ks)))]
    summary = {'rows': len(out), 'answer_bytes': ans_bytes, 'answer_tokens': ans_tok,
               'arm_a_answer_after_think_bpb': ans_nll / math.log(2) / ans_bytes,
               'arm_b_think_plus_answer_nll_nats': think_nll + ans_nll, 'think_nll_nats': think_nll, 'answer_nll_nats': ans_nll,
               'think_tokens_median_p90_max': [q(.5), q(.9), ks[-1]], 'per_row': out}
    Path(args.out).write_text(json.dumps(summary, indent=2, allow_nan=False))
    print({k: v for k, v in summary.items() if k != 'per_row'})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    g = s.add_parser('gen'); g.add_argument('--panel', required=True); g.add_argument('--out', required=True)
    g.add_argument('--port', type=int, default=19694); g.add_argument('--max-tokens', type=int, default=2048); g.set_defaults(f=gen)
    b = s.add_parser('build'); b.add_argument('--panel', required=True); b.add_argument('--traces', required=True); b.add_argument('--out', required=True); b.set_defaults(f=build)
    t = s.add_parser('split'); t.add_argument('--heads', required=True); t.add_argument('--panel', required=True, help='the built messages panel')
    t.add_argument('--tokenizer', required=True); t.add_argument('--out', required=True); t.set_defaults(f=split)
    a = p.parse_args()
    a.f(a)


if __name__ == '__main__':
    main()
