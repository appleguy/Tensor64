#!/usr/bin/env python3
"""Per-teacher student BPE (16k/24k) fit on teacher-written SFT answers (t-train.8, lead item 2).

Variants per teacher (qwen, nemo) x size (16384, 24576):
  ans = answers of the train split only (375 KB: tests whether answers alone can fill the vocab)
  mix = fit_v3 (P16's own fit corpus) + the train-split answers
Held-out = records whose source_family hashes into the 15% fold; scored on the reviewed (SFT-C) answers
and on the teacher's own answers for those records, plus the gate panel prompt length
(BOS USER question EOT ASSISTANT, as gate_dry_run.decode builds it). Same P1 envelope as P16.
Run: build_teacher_written_tokenizers.py SEEDS_DIR OUT_DIR  (python with tokenizers; t64-tokenize venv)
"""
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, trainers, models

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_closure_fit import CONTROLS, FIT_V3_PATH, byte_alphabet  # noqa: E402
import e2a_align as E  # noqa: E402

ROOT = HERE.parents[2]
P16 = Path('/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_bakeoff_v2/ind-16384/tokenizer.json')
SIZES = (16384, 24576)


def norm(t):
    return unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode('ascii')


def answer(r):
    return norm(next(t[1] for t in r['turns'] if t[0] == 'assistant'))


def heldout(r):
    return int(hashlib.sha256(r['source_family'].encode()).hexdigest(), 16) % 100 < 15


def train(texts, size, template):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = Tokenizer.from_str(json.dumps(template)).pre_tokenizer
    tr = trainers.BpeTrainer(vocab_size=size, min_frequency=2, show_progress=False,
                             special_tokens=[AddedToken(c, special=True, normalized=False) for c in CONTROLS],
                             initial_alphabet=sorted(byte_alphabet().values()))
    tok.train_from_iterator(texts, tr)
    return json.loads(tok.to_str())['model']


def main(seeds, out):
    seeds, out = Path(seeds), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    load = lambda n: [json.loads(l) for l in (seeds / n).open()]
    sets = {'ce': load('sq-ce.jsonl'), 'qwen': load('sq-qwen.jsonl'), 'nemo': load('sq-nemo.jsonl')}
    held = [i for i, r in enumerate(sets['ce']) if heldout(r)]
    train_i = [i for i in range(len(sets['ce'])) if i not in set(held)]
    fit = [norm(json.loads(l)['text']) for l in FIT_V3_PATH.open(encoding='utf-8')]
    p1 = json.loads(E.P1_PATH.read_text())
    questions = [json.loads(l)['question'] for l in (ROOT / 'experiments/g2b_evaluation_v1/gate_panel.jsonl').open()]
    bos, user, eot, asst = (p1['model']['vocab'].get(c) for c in ('<|t64_bos|>', '<|t64_user|>', '<|t64_eot|>', '<|t64_assistant|>'))
    rows = []
    cands = [('P16-control', P16)]
    for teacher in ('qwen', 'nemo'):
        ans = [answer(sets[teacher][i]) for i in train_i]
        for size in SIZES:
            for var, texts in (('ans', ans), ('mix', fit + ans)):
                d = out / f'{teacher}-{var}-{size}'
                d.mkdir(exist_ok=True)
                doc = dict(p1, model=dict(p1['model']))
                m = train(texts, size, p1)
                doc['model'] = dict(p1['model'], vocab=m['vocab'], merges=[list(x) if not isinstance(x, str) else x.split(' ', 1) for x in m['merges']])
                (d / 'tokenizer.json').write_text(json.dumps(doc, ensure_ascii=False))
                cands.append((f'{teacher}-{var}-{size}', d / 'tokenizer.json'))
    for name, path in cands:
        t = Tokenizer.from_file(str(path))
        v = len(json.loads(Path(path).read_text())['model']['vocab'])
        row = dict(name=name, vocab=v, path=str(path))
        for label, recs in (('reviewed', sets['ce']), ('qwen', sets['qwen']), ('nemo', sets['nemo'])):
            txt = [answer(recs[i]) for i in held]
            n = [len(t.encode(x, add_special_tokens=False).ids) for x in txt]
            ch = sum(len(x) for x in txt)
            row[f'tok_per_char_{label}'] = round(sum(n) / ch, 4)
            row[f'tok_per_answer_{label}'] = round(sum(n) / len(n), 2)
        pl = sorted(len(t.encode(q, add_special_tokens=False).ids) + 4 for q in questions)
        row['prompt_len_mean'] = round(sum(pl) / len(pl), 2)
        row['prompt_len_p95'] = pl[int(0.95 * (len(pl) - 1))]
        row['prompt_len_max'] = pl[-1]
        rows.append(row)
        print(json.dumps(row))
    (out / 'metrics.json').write_text(json.dumps(dict(n_train=len(train_i), n_heldout=len(held), rows=rows), indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:3])
