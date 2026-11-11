"""Fail closed on missing or incomplete streamed GPU QAT validation output."""
import argparse
import json
from pathlib import Path


def validate(path, expected_cases, expected_methods, require_dev=False, require_dev_weight=False):
    events = []
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        try: item = json.loads(line)
        except json.JSONDecodeError: continue
        if isinstance(item, dict): events.append(item)
    summaries = [x for x in events if 'device' in x and 'records' in x]
    if len(summaries) != 1: raise ValueError('missing or ambiguous benchmark summary')
    summary = summaries[0]
    if (not summary['device'] or (require_dev and summary.get('dev_rows') is not True)
            or (require_dev_weight and summary.get('dev_weight') is not True)):
        raise ValueError('missing device or DEV evidence')
    passes = {(x.get('case'), x.get('method')) for x in events if x.get('event') == 'pass'}
    records = {(x.get('case'), x.get('method')) for x in summary['records']
               if isinstance(x.get('milliseconds'), (int, float)) and 0 < x['milliseconds'] < float('inf')}
    for case in expected_cases:
        if (case, 'kv') not in passes: raise ValueError(f'missing KV validation for {case}')
        for method in expected_methods:
            if (case, method) not in passes or (case, method) not in records:
                raise ValueError(f'missing validation for {case}/{method}')
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('log')
    p.add_argument('--cases', nargs='+', required=True)
    p.add_argument('--methods', nargs='+', required=True)
    p.add_argument('--require-dev', action='store_true')
    p.add_argument('--require-dev-weight', action='store_true')
    a = p.parse_args()
    validate(a.log, a.cases, a.methods, a.require_dev, a.require_dev_weight)


if __name__ == '__main__': main()
