#!/usr/bin/env python3
"""E2a: CPU-only byte-span alignment audit, teacher x student tokenizers (tokenizers only, no models).

Spans are minimal consecutive byte ranges whose right ends are token boundaries in BOTH tokenizations.
Usage: e2a_align.py [out.json]
"""
import bisect, json, sys, unicodedata
from pathlib import Path
from tokenizers import Tokenizer
from choice import byte_alphabet

V = Path('/Volumes/Vault/Agentic/Tensor64/working')
TP = V / 'training_panel/distillation_tokenizer_20261022'
P = Path('/Volumes/NVM/Tensor64-Private/working')
ROOT = Path(__file__).resolve().parents[2]
TEACHERS = {
    'Nemotron3.5': P / 'teacher_instruction_transfer_20261101/nemotron-post/tokenizer.json',
    'Qwen3.6': TP / 'teacher_landscape_20261023/downloads/qwen3.6-35B-A3B/tokenizer.json',
    'LFM2.5': P / 'teacher_instruction_transfer_20261101/lfm-post/tokenizer.json',
    'Granite4.1': TP / 'teacher_landscape_20261023/downloads/granite-4.1-8b-base/tokenizer.json',
    'Mellum2': P / 'teacher_tokenizers_20261110/Mellum2-12B-A2.5B-Instruct.tokenizer.json',
    'Gemma4': P / 'teacher_tokenizers_20261110/gemma-4-26B-A4B-it.tokenizer.json',
    'Xing4.0': P / 'teacher_tokenizers_20261110/Xing4.0-29B-A4B.tokenizer.model',
    'Ling3.0': TP / 'lfm24_teacher_public_tokenizers_v1/Ling3tiny_ORIGINAL.tokenizer.json',
}
V4 = V / 'tokenizer_choice_v4'
P1_PATH = ROOT / 'g2b_tokenizer/p1_v1/tokenizer.json'
if not P1_PATH.exists() and (ROOT / 'experiments/g2b_tokenizer/p1_v1/tokenizer.json').exists():
    P1_PATH = ROOT / 'experiments/g2b_tokenizer/p1_v1/tokenizer.json'
STUDENTS = {
    'Mellum2-4096': V4 / 'Mellum2-4096/tokenizer.json',
    'Mellum2-8192': V4 / 'Mellum2-8192/tokenizer.json',
    'Mellum2-16384': V4 / 'Mellum2-16384/tokenizer.json',
    'Ling3.0-4096': V4 / 'Ling3.0-4096/tokenizer.json',
    'Ling3.0-8192': V4 / 'Ling3.0-8192/tokenizer.json',
    'Ling3.0-16384': V4 / 'Ling3.0-16384/tokenizer.json',
    'p1-16K': P1_PATH,
    'bpe-12K': V / 'tokenizer_choice_v3/bpe-12288/tokenizer.json',
    'superbpe-16K': V / 'tokenizer_choice_v3/superbpe-16384/stage2/tokenizer.json',
    'Nemotron3.5-4096': V4 / 'Nemotron3.5-4096/tokenizer.json',
    'Nemotron3.5-8192': V4 / 'Nemotron3.5-8192/tokenizer.json',
    'Nemotron3.5-16384': V4 / 'Nemotron3.5-16384/tokenizer.json',
    'LFM2.5-4096': V4 / 'LFM2.5-4096/tokenizer.json',
    'LFM2.5-8192': V4 / 'LFM2.5-8192/tokenizer.json',
    'LFM2.5-16384': V4 / 'LFM2.5-16384/tokenizer.json',
    'Qwen3.6-4096': V4 / 'Qwen3.6-4096/tokenizer.json',
    'Qwen3.6-8192': V4 / 'Qwen3.6-8192/tokenizer.json',
    'Qwen3.6-16384': V4 / 'Qwen3.6-16384/tokenizer.json',
}
PANEL = V / 'tokenizer_choice_v2/lockbox.jsonl'
INV = {v: k for k, v in byte_alphabet().items()}


def normalize(t):
    return unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode('ascii')


def ends(tok, text):
    if hasattr(tok, 'IdToPiece'):  # SentencePiece: byte offsets from pieces
        pr = tok.encode(text, return_type='proto')
        out = [p.end for p in pr.pieces if p.end > p.begin]
        if not out or out[-1] != len(text.encode()):
            raise ValueError('spm offsets')
        return out
    e = tok.encode(text, add_special_tokens=False)
    try:  # ByteLevel vocab: exact raw bytes per token
        out, n = [], 0
        for t in e.tokens:
            n += len(bytes(INV[c] for c in t))
            out.append(n)
        if n != len(text.encode()):
            raise ValueError('byte mismatch')
        return out
    except KeyError:  # non-ByteLevel (e.g. Gemma): ASCII char offsets == byte offsets
        out = [o[1] for o in e.offsets if o[1] > o[0]]
        if not out or out[-1] != len(text.encode()):
            raise ValueError('offset mismatch')
        return sorted(set(out))


def pct(v, f):
    return v[min(len(v) - 1, int(f * len(v)))] if v else 0


def audit(teacher, student, texts):
    spans_b, spans_tt, spans_ts = [], [], []
    cls = {'1:1': 0, '1:many': 0, 'many:1': 0, 'many:many': 0}
    nt = ns = total = covered = long16 = fail = 0
    for text in texts:
        try:
            et, es = ends(teacher, text), ends(student, text)
        except (ValueError, KeyError):
            fail += 1
            continue
        b = len(text.encode())
        common = sorted(set(et) & set(es))
        assert common and common[-1] == b  # full-text end is always shared
        pt = ps = prev = 0
        for c in common:
            kt = bisect.bisect_right(et, c) - pt
            ks = bisect.bisect_right(es, c) - ps
            pt += kt; ps += ks
            cls[('1' if kt == 1 else 'many') + ':' + ('1' if ks == 1 else 'many')] += 1
            spans_b.append(c - prev); spans_tt.append(kt); spans_ts.append(ks)
            if max(kt, ks) > 16:
                long16 += c - prev
            prev = c
        nt += len(et); ns += len(es); total += b; covered += b
    for v in (spans_b, spans_tt, spans_ts):
        v.sort()
    n = len(spans_b)
    return {'texts': len(texts) - fail, 'failed_texts': fail, 'spans': n, 'classes': cls,
            'span_bytes_p50_p95_p99': [pct(spans_b, f) for f in (.5, .95, .99)],
            'span_teacher_tok_p50_p95_p99': [pct(spans_tt, f) for f in (.5, .95, .99)],
            'span_student_tok_p50_p95_p99': [pct(spans_ts, f) for f in (.5, .95, .99)],
            'NT_over_NS': round(nt / ns, 4) if ns else None,
            'byte_share_in_spans_over_16_tok': round(long16 / total, 4) if total else None,
            'byte_equal_offsets': True, 'spans_per_student_token': round(n / ns, 4) if ns else None,
            'cache_bytes_per_1M_student_tokens': round(12 * nt / ns * 1e6 + 24 * n / ns * 1e6) if ns else None}


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('e2a_align.json')
    rows = [json.loads(l) for l in PANEL.open(encoding='utf-8')]
    texts = []
    for r in rows:
        texts += [normalize(r['prompt']), normalize(r['answer'])]
    texts = [t for t in texts if t]
    res, skipped = {}, {}
    studs = {}
    for n, p in STUDENTS.items():
        if p.exists():
            studs[n] = Tokenizer.from_file(str(p))
        else:
            skipped[n] = str(p)
    for tn, tp in TEACHERS.items():
        if not tp.exists():
            skipped[tn] = str(tp); continue
        if tp.suffix == '.model':
            try:
                import sentencepiece as spm
                tt = spm.SentencePieceProcessor(model_file=str(tp))
            except Exception as e:
                skipped[tn] = f'SentencePiece error: {e}'
                continue
        else:
            tt = Tokenizer.from_file(str(tp))
        for sn, st in studs.items():
            try:
                res[f'{tn}|{sn}'] = audit(tt, st, texts)
            except Exception as e:
                skipped[f'{tn}|{sn}'] = str(e)
    out.write_text(json.dumps({'panel': str(PANEL), 'texts': len(texts), 'results': res, 'skipped': skipped}, indent=1))
    print(f'{"pair":28} spans/NS NT/NS  span-tok-p95(T/S) >16tok-bytes B/1Mtok  fail')
    for k, d in res.items():
        print(f'{k:28} {d["spans_per_student_token"]:.3f}    {d["NT_over_NS"]:.3f}  {d["span_teacher_tok_p50_p95_p99"][1]}/{d["span_student_tok_p50_p95_p99"][1]}        {d["byte_share_in_spans_over_16_tok"]}   {d["cache_bytes_per_1M_student_tokens"]}  {d["failed_texts"]}')
    print('skipped:', skipped)


if __name__ == '__main__':
    main()
