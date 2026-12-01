"""S4 chat corpus -> P16/b-vi34 chat-template SFT records fitted to the window, deduped against the eval panels.

Dedupe sets: coherence-panel questions (every admitted-validation question plus the fixed GENERAL prompts), the
391-answer panel (prompt+answer), seqkd2133 messages, and the smoltalk test split (rows from the test parquet are
dropped by id; the receipt's first-prompt SHA lock was already enforced by the S4 screen). Matching is on normalized
text (exact, any message) and on 13-gram overlap of user turns against panel user text.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from experiments.g2b_sft_design.templates import chat, load_tokenizer


def norm(t):
    return re.sub(r'\W+', ' ', t.lower()).strip()


def grams(t, n=13):
    w = norm(t).split()
    return {hash(' '.join(w[i:i + n])) for i in range(len(w) - n + 1)}


def rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--s4', type=Path, nargs='+', required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--admitted', type=Path, required=True)
    ap.add_argument('--answer-panel', type=Path, required=True)
    ap.add_argument('--seqkd', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--token-budget', type=int, default=19_000_000)
    ap.add_argument('--seed', type=int, default=1996)
    ap.add_argument('--seq', type=int, default=256)
    ap.add_argument('--holdout-frac', type=float, default=0.05)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    tok = load_tokenizer(a.tokenizer)

    panel_exact, panel_user_grams = set(), set()
    for r in rows(a.admitted):  # superset of the coherence panel's held-out questions
        panel_exact.add(norm(r['turns'][0][1]))
        panel_user_grams |= grams(r['turns'][0][1])
    import ast  # read GENERAL without importing torch
    tree = ast.parse((Path(__file__).parent / 'sft_panel.py').read_text())
    GENERAL = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and any(getattr(t, 'id', '') == 'GENERAL' for t in n.targets))
    for q in GENERAL:
        panel_exact.add(norm(q))
    for r in rows(a.answer_panel):
        panel_exact.add(norm(r['prompt'])); panel_exact.add(norm(r['answer']))
        panel_user_grams |= grams(r['prompt'])
    for r in rows(a.seqkd):
        for m in r['messages']:
            panel_exact.add(norm(m['content']))
            if m['role'] == 'user':
                panel_user_grams |= grams(m['content'])

    kept, drop = [], Counter()
    for path in a.s4:
        for line in open(path, encoding='utf8'):
            r = json.loads(line)
            if ':test-' in r['id']:
                drop['smoltalk_test_id'] += 1; continue
            msgs = [(m['role'], m['content']) for m in r['messages']]
            if any(norm(t) in panel_exact for _, t in msgs):
                drop['exact_panel'] += 1; continue
            if any(role == 'user' and grams(t) & panel_user_grams for role, t in msgs):
                drop['13gram_panel'] += 1; continue
            n_full = len(msgs)
            ids = None
            while msgs:  # longest whole-turn prefix that ends on an assistant answer and fits the window
                try:
                    ids, _ = chat(tok, msgs, max_tokens=a.seq)
                    break
                except ValueError:
                    msgs = msgs[:-2] if len(msgs) > 2 and msgs[-1][0] == 'assistant' else []
            if ids is None:
                drop['first_exchange_too_long_or_invalid'] += 1; continue
            if len(msgs) < n_full:
                drop['trimmed_to_prefix'] += 1
            kept.append((r['id'], msgs, len(ids)))
    random.Random(a.seed).shuffle(kept)
    out, total = [], 0
    for rid, msgs, n in kept:
        if total + n > a.token_budget:
            break
        total += n
        out.append({'record_id': 's4:' + rid, 'accepted_for_training': True, 'turns': [list(m) for m in msgs]})
    a.out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out), encoding='utf8')
    rep = {'fitting_after_dedupe': len(kept), 'selected': len(out), 'selected_tokens': total, 'dropped': dict(drop),
           'out_sha256': hashlib.sha256(a.out.read_bytes()).hexdigest()}
    a.out.with_suffix('.report.json').write_text(json.dumps(rep, indent=2) + '\n')
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
