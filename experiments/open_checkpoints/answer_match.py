#!/usr/bin/env python3
"""answer_match.py [--log] DIR[=RUN_ID] ...

All-form answer match from a scored directory's q98.json and reword.json: each of the 98 Q98 items averages its five
forms (fill-in included), each of the 219 reworded facts its three, and the 317 items weigh equally. Percent. The hit
rule is the reporters' (q98_report.py, reword report.py): the gold answer as whole words in the reply's first line.
answer_match_stop.* additionally requires a recorded EOS or LF within ten model-native tokens (same weighting).
With --log, writes the values to RUN_ID, only after the run's per-form free_right metrics equal the directory's.
Author: tensor64-training-infra (Claude Sonnet 5.6)."""
import json, re, sys, time, urllib.request
from pathlib import Path

Q = Path('/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/specialists/quality')
MLFLOW = 'http://wrx80:5050/api/2.0/mlflow/'
PREFIX = 'score.slm_q98_reword.'
norm = lambda s: ' ' + ' '.join(re.sub(r'[^a-z0-9]+', ' ', s.lower()).split()) + ' '


def golds():
    everyday = [l.split('\t')[2] for l in (Q / 'facts-levers-20261222/everyday.tsv').read_text().splitlines()]
    lines = (Q / 'reword-20261222/facts.tsv').read_text().splitlines()
    col = lines[0].split().index('answer')
    return everyday, [l.split('\t')[col] for l in lines[1:]]


def hits(folder, name, answers, forms):
    text = json.loads((folder / f'{name}.json').read_text())['text']
    assert len(text) == len(answers) * forms, (folder, name, len(text))
    return [[norm(a) in norm(text[i * forms + v].split('\n')[0]) for v in range(forms)] for i, a in enumerate(answers)]


def stops(folder, name, rows):
    """rows of gold hits, kept only where the reply also ended by EOS or LF within ten tokens."""
    j = json.loads((folder / f'{name}.json').read_text())
    n = len(rows[0])
    ok = [end in ('eos', 'lf') and len(t) <= 10 for end, t in zip(j['ended'], j['tokens'])]
    assert len(ok) == len(rows) * n, (folder, name, len(ok))
    return [[h and ok[i * n + v] for v, h in enumerate(row)] for i, row in enumerate(rows)]


def api(path, body=None):
    req = urllib.request.Request(MLFLOW + path, json.dumps(body).encode() if body else None,
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main(argv):
    log = '--log' in argv
    q98_gold, reword_gold = golds()
    assert (len(q98_gold), len(reword_gold)) == (98, 219)
    for spec in (a for a in argv if a != '--log'):
        folder, _, run = spec.partition('=')
        folder = Path(folder)
        q, r = hits(folder, 'q98', q98_gold, 5), hits(folder, 'reword', reword_gold, 3)
        item = lambda rows: [sum(x) / len(x) for x in rows]
        pct = lambda xs: 100 * sum(xs) / len(xs)
        values = {'answer_match.all_forms.q98': pct(item(q)), 'answer_match.all_forms.reword': pct(item(r)),
                  'answer_match.all_forms.items317': pct(item(q) + item(r))}
        qs, rs = stops(folder, 'q98', q), stops(folder, 'reword', r)
        values.update({'answer_match_stop.all_forms.q98': pct(item(qs)),
                       'answer_match_stop.all_forms.reword': pct(item(rs)),
                       'answer_match_stop.all_forms.items317': pct(item(qs) + item(rs)),
                       'answer_match_stop.reword.held': pct([x[2] for x in rs])})
        held = sum(x[2] for x in rs)
        print(folder.name, ' '.join(f'{k.rsplit(".", 1)[1]}={v:.2f}' for k, v in values.items() if k.startswith('answer_match.')),
              f"stop317={values['answer_match_stop.all_forms.items317']:.3f} held={held}", run, end='')
        if log and run:
            have = {m['key']: m['value'] for m in api('runs/get?run_id=' + run)['run']['data']['metrics']}
            forms = [(f'q98.{f}', q, v) for v, f in enumerate(('plain', 'one_example_first', 'two_examples_first', 'old_two_examples'))]
            forms += [(f'reword.all.{f}', r, v) for v, f in enumerate(('taught', 'reworded', 'held'))]
            for key, rows, v in forms:
                want = 100 * sum(x[v] for x in rows) / len(rows)
                assert abs(have[PREFIX + key + '.free_right'] - want) < 1e-3, (folder.name, run, key, want)
            now = int(time.time() * 1000)
            api('runs/log-batch', {'run_id': run, 'metrics': [{'key': k, 'value': v, 'timestamp': now, 'step': 0}
                                                              for k, v in values.items()]})
            print(' logged', end='')
        print()


if __name__ == '__main__':
    main(sys.argv[1:])
