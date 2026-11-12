#!/usr/bin/env python3
"""Human-reference answer panel for b-tox from the frozen E0 v2 dev split (family-neutral arm).

Rows are prompt/answer (+id, kind, fold) for nemotron_single_reference.py --answer-panel. The dev split is cut by
sha256(id) into fit/report folds so a per-teacher temperature can be fit on `fit` and reported on `report`.
The lockbox is never read.
"""
import argparse
import hashlib
import json
from pathlib import Path


def fold(row_id):
    return 'fit' if int(hashlib.sha256(row_id.encode()).hexdigest(), 16) % 2 == 0 else 'report'


def build(frozen, out):
    rows = []
    for line in Path(frozen).read_text(encoding='utf8').splitlines():
        r = json.loads(line)
        if r['split'] != 'dev' or r['provenance'] != 'human':
            continue
        rows.append({'id': r['id'], 'kind': r['kind'], 'fold': fold(r['id']), 'prompt': r['prompt'], 'answer': r['reference']})
    rows.sort(key=lambda r: r['id'])
    body = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    Path(out).write_text(body, encoding='utf8')
    return len(rows), hashlib.sha256(body.encode()).hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    print(*build(a.frozen, a.out))
