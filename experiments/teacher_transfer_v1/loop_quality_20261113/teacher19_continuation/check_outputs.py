#!/usr/bin/env python3
"""Check produced files against the pinned panel contract, without loading a model.

This checks structure, prompt bindings and reported aggregates, not execution
authentication, held-out reference correctness, admission or model quality.
"""
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import stat

from destination_commands import TOKENIZER_SHA
from transfer_plan import FINALS

ARCH_SHA = 'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92'
PANEL_SHA = 'bd93761e278f6edc5bb05b047063fe35134f12ac6a9ab7462aba821cf78036dd'
QUESTIONS_SHA = '8679799943be14d1127b0a8d119332e68bf3d0c04fbfb040ac5adfa8eb533aa6'
EXPORT_FILES = {'g3_rows.bin', 'z3_head.bin', 'engram_kv_fused.bin', 'engram_norms.bin',
                'g3_router.bin', 'x5_resident.bin', 'sol11_bank.bin', 'sol11_bank.bin.json'} | {
                    f'x5v6_core_{i}.bin' for i in range(5)}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def panel_inputs(panel_source, loop_questions):
    source, questions = Path(panel_source), Path(loop_questions)
    if sha(source) != PANEL_SHA or sha(questions) != QUESTIONS_SHA:
        raise ValueError('panel source or question identity mismatch')
    # Read the pinned constant without importing the CUDA panel module.
    tree = ast.parse(source.read_text(encoding='utf-8'))
    general = next(ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign) and any(
                       isinstance(t, ast.Name) and t.id == 'GENERAL' for t in node.targets))
    with questions.open(encoding='utf-8') as f:
        extra = [json.loads(line) for line in f]
    expected = [(r.get('kind', 'extra'), r['question']) for r in extra if r.get('question')]
    if len(expected) != 400 or len(general) != 20:
        raise ValueError('unexpected pinned panel shape')
    return general, expected


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_panel(path, sampler):
    summary = json.loads((path / 'summary.json').read_text())
    if not isinstance(summary, dict) or summary.get('sampler') != sampler:
        raise ValueError('panel sampler mismatch')
    rows = []
    with (path / 'generations.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if (not isinstance(row, dict)
                    or not all(isinstance(row.get(k), str) for k in ('kind', 'prompt', 'gen'))
                    or not row['kind'] or not row['prompt']
                    or row.get('stop') not in ('eos', 'eot', 'window')
                    or type(row.get('n_tokens')) is not int
                    or type(row.get('prompt_tokens')) is not int
                    or not 1 <= row['prompt_tokens'] < 256
                    or not 1 <= row['n_tokens'] <= 256 - row['prompt_tokens']
                    or type(row.get('max_4gram')) is not int or row['max_4gram'] < 0
                    or not number(row.get('distinct2')) or not 0 <= row['distinct2'] <= 1
                    or 'f1' not in row
                    or (row['f1'] is not None and (not number(row['f1']) or not 0 <= row['f1'] <= 1))):
                raise ValueError('invalid generation row')
            rows.append(row)
    if not rows:
        raise ValueError('incomplete generations')
    groups = {}
    for row in rows:
        groups.setdefault(row['kind'], []).append(row)
    # Reproduce the pinned producer's aggregation, including eot != eos and
    # mean_f1 over only non-null references. No correctness claim is made.
    for kind, rs in [*groups.items(), ('all', rows)]:
        n = len(rs)
        fs = [r['f1'] for r in rs if r['f1'] is not None]
        expected = dict(n=n, eos_rate=round(sum(r['stop'] == 'eos' for r in rs) / n, 3),
                        window_rate=round(sum(r['stop'] == 'window' for r in rs) / n, 3),
                        mean_tokens=round(sum(r['n_tokens'] for r in rs) / n, 1),
                        loop_rate=round(sum(r['max_4gram'] >= 3 for r in rs) / n, 3),
                        mean_distinct2=round(sum(r['distinct2'] for r in rs) / n, 3),
                        mean_f1=round(sum(fs) / max(1, len(fs)), 3))
        actual = summary.get(kind)
        if (not isinstance(actual, dict) or type(actual.get('n')) is not int
                or any(not number(actual.get(k)) or actual[k] != v for k, v in expected.items())):
            raise ValueError('panel aggregate mismatch: ' + kind)
    extra_keys = set(summary) - set(groups) - {'all', 'sampler', 'int_attention_max_abs',
                                              'int_attention_int32_headroom_x'}
    maximum = summary.get('int_attention_max_abs')
    headroom = summary.get('int_attention_int32_headroom_x')
    if (extra_keys or not number(maximum) or not 0 <= maximum < 2 ** 31
            or not number(headroom) or headroom != round(2 ** 31 / max(maximum, 1), 2)):
        raise ValueError('panel attention summary mismatch')
    return rows


def check(root, arm, *, panel_source, loop_questions):
    root = Path(root)
    if arm not in FINALS or not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError('invalid arm or root')
    general, expected_loop = panel_inputs(panel_source, loop_questions)
    # Refuse links and non-regular files anywhere in this attempt. Paths and
    # hashes only are returned; generated prompts and answers are never emitted.
    files = []
    for p in root.rglob('*'):
        mode = p.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError('unsafe output entry')
        if stat.S_ISREG(mode):
            files.append(p)
    manifest = json.loads((root / 'export/manifest.json').read_text())
    if (manifest.get('schema') != 't64-g3-export-v1' or manifest.get('checkpoint_sha256') != FINALS[arm]
            or manifest.get('architecture_sha256') != ARCH_SHA or manifest.get('tokenizer_sha256') != TOKENIZER_SHA
            or manifest.get('context') != 256 or set(manifest.get('files', {})) != EXPORT_FILES):
        raise ValueError('export identity mismatch')
    for name, info in manifest['files'].items():
        path = root / 'export' / name
        if not path.is_file() or path.stat().st_size != info.get('bytes') or sha(path) != info.get('sha256'):
            raise ValueError('export file mismatch: ' + name)
    paired = []
    for directory, sampler in (('panel-t75', 't75'), ('panel-greedy', 'greedy')):
        rows = read_panel(root / directory, sampler)
        counts = Counter(r['kind'] for r in rows)
        held = counts['heldout']
        if (not 1 <= held <= 40 or counts != {'heldout': held, 'general': 20, 'history': 8}
                or [r['kind'] for r in rows] != ['heldout'] * held + ['general'] * 20 + ['history'] * 8
                or [r['prompt'] for r in rows[held:held + 20]] != general
                or any(r['prompt'] != rows[i % held]['prompt'] for i, r in enumerate(rows[-8:]))):
            raise ValueError('standard panel prompt mismatch')
        paired.append([(r['kind'], r['prompt'], r['prompt_tokens']) for r in rows])
    if paired[0] != paired[1]:
        raise ValueError('paired panel prompt mismatch')
    loop = read_panel(root / 'loop400', 'greedy')
    if [(r['kind'], r['prompt']) for r in loop] != expected_loop:
        raise ValueError('loop question identity or order mismatch')
    return {'arm': arm, 'checkpoint_sha256': FINALS[arm], 'authorization': False,
            'quality_equivalence': False, 'panel_execution_authenticated': False,
            'panel_source_sha256': PANEL_SHA, 'loop_questions_sha256': QUESTIONS_SHA,
            'files': [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size, 'sha256': sha(p)}
                      for p in sorted(files)]}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('arm', choices=tuple(FINALS))
    parser.add_argument('--panel-source', type=Path, required=True)
    parser.add_argument('--loop-questions', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.arm, panel_source=args.panel_source,
                           loop_questions=args.loop_questions), sort_keys=True))
