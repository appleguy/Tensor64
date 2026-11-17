#!/usr/bin/env python3
"""t-train.8 lead item 1: per-teacher student BPE at 12K/16K (mix = fit_v3 + teacher train-split answers).
Reports bytes/token on each teacher's answer text (held-out fold), decode-table bytes (offsets 4(V+1) + piece pool),
and control-id binding vs P16 (controls 0..8 incl. EOT). No freeze. Run: per_teacher_12k16k.py SEEDS_DIR OUT_DIR (t64-tokenize venv)."""
import json, sys
from pathlib import Path
from tokenizers import Tokenizer
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_teacher_written_tokenizers as B  # noqa: E402
from build_closure_fit import CONTROLS, FIT_V3_PATH  # noqa: E402
import e2a_align as E  # noqa: E402
SIZES = (12288, 16384)

def bytelevel_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

def table_bytes(path):
    doc = json.loads(Path(path).read_text()); m = doc['model']; v = len(m['vocab'])
    special = {a['content'] for a in doc['added_tokens'] if a['special']}; dec = bytelevel_decoder()
    pool = sum(len(t.encode()) if t in special else len(bytes(dec[c] for c in t)) for t in m['vocab'])
    return v, 4 * (v + 1) + pool, pool

def main(seeds, out):
    seeds, out = Path(seeds), Path(out); out.mkdir(parents=True, exist_ok=True)
    load = lambda n: [json.loads(l) for l in (seeds / n).open()]
    sets = {'reviewed': load('sq-ce.jsonl'), 'qwen': load('sq-qwen.jsonl'), 'nemo': load('sq-nemo.jsonl')}
    held = [i for i, r in enumerate(sets['reviewed']) if B.heldout(r)]
    hs = set(held); tr = [i for i in range(len(sets['reviewed'])) if i not in hs]
    fit = [B.norm(json.loads(l)['text']) for l in FIT_V3_PATH.open(encoding='utf-8')]
    p1 = json.loads(E.P1_PATH.read_text())
    cands = [('P16-control-16384', B.P16)]
    for teacher in ('qwen', 'nemo'):
        ans = [B.answer(sets[teacher][i]) for i in tr]
        for size in SIZES:
            d = out / f'{teacher}-mix-{size}'; d.mkdir(exist_ok=True)
            m = B.train(fit + ans, size, p1)
            doc = dict(p1, model=dict(p1['model'], vocab=m['vocab'], merges=[list(x) if not isinstance(x, str) else x.split(' ', 1) for x in m['merges']]))
            (d / 'tokenizer.json').write_text(json.dumps(doc, ensure_ascii=False)); cands.append((d.name, d / 'tokenizer.json'))
    p16v = json.loads(Path(B.P16).read_text())['model']['vocab']
    rows = []
    for name, path in cands:
        t = Tokenizer.from_file(str(path)); v, dec_b, pool = table_bytes(path)
        mv = json.loads(Path(path).read_text())['model']['vocab']
        row = dict(name=name, vocab=v, decode_table_bytes=dec_b, piece_pool_bytes=pool,
                   controls_match_p16=all(mv.get(c) == p16v.get(c) for c in CONTROLS), control_ids={c: mv.get(c) for c in CONTROLS})
        for label in ('qwen', 'nemo', 'reviewed'):
            txt = [B.answer(sets[label][i]) for i in held]
            n = [len(t.encode(x, add_special_tokens=False).ids) for x in txt]
            row[f'bytes_per_token_{label}'] = round(sum(len(x.encode()) for x in txt) / sum(n), 3)
            row[f'tokens_per_answer_{label}'] = round(sum(n) / len(n), 2)
        rows.append(row); print(json.dumps({k: v for k, v in row.items() if k != 'control_ids'}))
    (out / 'metrics.json').write_text(json.dumps(dict(n_train=len(tr), n_heldout=len(held), rows=rows), indent=1))
main(*sys.argv[1:3])
