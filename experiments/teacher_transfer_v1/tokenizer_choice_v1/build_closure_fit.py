#!/usr/bin/env python3
"""Build teacher-closure subset BPE tokenizers (4K/8K/16K) for Nemotron3.5, LFM2.5, Qwen3.6.

Restricted to a valid closed merge set: every kept merge's two parents are kept,
ranks preserved, student-native reserved control IDs (0..8) preserved, and
normalised-ASCII ABI (NFKD to ASCII; byte bases retained, no byte fallback required).
Fitted on fit_v3 corpus. Evaluated on E1 panel and e2a_align.
"""
import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import unicodedata
from tokenizers import Tokenizer

V = Path('/Volumes/Vault/Agentic/Tensor64/working')
P = Path('/Volumes/NVM/Tensor64-Private/working')
TP = V / 'training_panel/distillation_tokenizer_20261022'
ROOT = Path(__file__).resolve().parents[2]
if (ROOT / 'experiments/g2b_tokenizer').exists():
    sys.path.insert(0, str(ROOT / 'experiments/g2b_tokenizer'))
elif (ROOT / 'g2b_tokenizer').exists():
    sys.path.insert(0, str(ROOT / 'g2b_tokenizer'))
from train import CONTROLS, byte_alphabet

TEACHERS = {
    'Nemotron3.5': P / 'teacher_instruction_transfer_20261101/nemotron-post/tokenizer.json',
    'LFM2.5': P / 'teacher_instruction_transfer_20261101/lfm-post/tokenizer.json',
    'Qwen3.6': TP / 'teacher_landscape_20261023/downloads/qwen3.6-35B-A3B/tokenizer.json',
    'Mellum2': P / 'teacher_tokenizers_20261110/Mellum2-12B-A2.5B-Instruct.tokenizer.json',
    'Ling3.0': TP / 'lfm24_teacher_public_tokenizers_v1/Ling3tiny_ORIGINAL.tokenizer.json',
}
# Certified non-ByteLevel / dummy-prefix teachers skipped:
# Gemma4: normalizer space->▁, SPM piece-to-byte / dummy-prefix semantics, lacks 256 byte bases
# Xing4.0: SentencePiece model_type=2 BPE lacks ByteLevel BPE byte alphabet and merges json
SIZES = [4096, 8192, 16384]
FIT_V3_PATH = V / 'tokenizer_choice_v3/fit_v3.jsonl'
PANEL_PATH = V / 'tokenizer_choice_v2/lockbox.jsonl'
OUT_DIR = V / 'tokenizer_choice_v4'
INV = {v: k for k, v in byte_alphabet().items()}


def normalize(t):
    return unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode('ascii')


def file_sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def english_piece(t):
    return all(c in INV and (INV[c] in (9, 10, 13) or 32 <= INV[c] <= 126) for c in t)


def build_teacher_closure(source_path, texts, size, teacher_tok=None, freq=None, stats=None):
    doc = json.loads(Path(source_path).read_text())
    model = doc['model']
    if model['type'] != 'BPE':
        raise ValueError('requires byte-level BPE')
    doc['normalizer'] = None
    if model.get('continuing_subword_prefix') or model.get('end_of_word_suffix'):
        raise ValueError('unsupported BPE semantics')
    if teacher_tok is None:
        teacher_tok = Tokenizer.from_file(str(source_path))
        teacher_tok.encode_special_tokens = True

    specials = {x['content'] for x in doc['added_tokens']}
    bases = set(byte_alphabet().values())
    if not bases <= model['vocab'].keys():
        raise ValueError('source lacks all byte bases')
    if bases & specials or set(CONTROLS) & model['vocab'].keys():
        raise ValueError('control collision')

    if freq is None:
        freq = Counter(t for text in texts for t in teacher_tok.encode(text, add_special_tokens=False).tokens if t not in specials)

    merges = [tuple(m.split(' ', 1) if isinstance(m, str) else m) for m in model['merges']]
    parents = {}
    for rank, (a, b) in enumerate(merges):
        if a + b in model['vocab'] and a + b not in specials:
            parents.setdefault(a + b, []).append((rank, a, b))

    selected = set(bases)
    capacity = size - len(CONTROLS)
    if capacity < len(bases):
        raise ValueError('vocabulary too small for ABI')

    def ancestry(token):
        found, active = set(), set()
        def visit(t, before_rank, strict):
            if t in bases:
                return True
            if t in active or not english_piece(t):
                return False
            active.add(t)
            for rank, a, b in parents.get(t, ()):
                if strict and rank >= before_rank:
                    break
                before = found.copy()
                if visit(a, rank, strict) and visit(b, rank, strict):
                    found.add(t)
                    active.remove(t)
                    return True
                found.clear(); found.update(before)
            active.remove(t)
            return False
        if visit(token, len(merges), True):
            return found - selected
        found.clear(); active.clear()
        return found - selected if visit(token, len(merges), False) else None

    ranked = sorted(
        (t for t in model['vocab'] if t not in specials and t not in bases and english_piece(t)),
        key=lambda t: (-freq[t], model['vocab'][t])
    )
    direct = set()
    for token in ranked:
        if token in selected:
            continue
        closure = ancestry(token)
        if closure is not None and len(selected) + len(closure) <= capacity:
            selected.update(closure)
            direct.add(token)
        if len(selected) == capacity:
            break

    if stats is not None:
        stats.update(
            direct_observed=sum(freq[t] > 0 for t in direct),
            direct_filler=sum(freq[t] == 0 for t in direct),
            closure=len(selected - bases - direct),
            observed_pieces=sum(freq[t] > 0 for t in selected - bases),
            unobserved_pieces=sum(freq[t] == 0 for t in selected - bases),
        )

    if len(selected) != capacity:
        raise ValueError(f'cannot fill target size: {len(selected) + len(CONTROLS)}')

    vocab = {t: i for i, t in enumerate(CONTROLS)}
    for t in sorted(selected, key=lambda t: model['vocab'][t]):
        vocab[t] = len(vocab)
    model['vocab'] = vocab
    model['merges'] = [[a, b] for a, b in merges if a in selected and b in selected and a + b in selected]
    model['unk_token'] = None
    model['ignore_merges'] = bool(model.get('ignore_merges', False))
    doc['added_tokens'] = [
        dict(id=i, content=t, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
        for i, t in enumerate(CONTROLS)
    ]
    doc['post_processor'] = None
    return doc, freq


def main():
    print(f'Loading fit corpus from {FIT_V3_PATH}...')
    t0 = time.time()
    with FIT_V3_PATH.open(encoding='utf-8') as f:
        fit_texts = [normalize(json.loads(line)['text']) for line in f]
    print(f'Loaded {len(fit_texts)} normalized texts in {time.time() - t0:.2f}s')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    built_paths = {}

    for teacher_name, source_path in TEACHERS.items():
        print(f'\n=== Processing {teacher_name} ({source_path}) ===')
        teacher_tok = Tokenizer.from_file(str(source_path))
        teacher_tok.encode_special_tokens = True

        # Precompute frequencies once for all sizes
        print(f'Computing token frequencies across fit_v3 for {teacher_name}...')
        t0 = time.time()
        doc = json.loads(source_path.read_text())
        specials = {x['content'] for x in doc['added_tokens']}
        freq = Counter(t for text in fit_texts for t in teacher_tok.encode(text, add_special_tokens=False).tokens if t not in specials)
        print(f'Counted {len(freq)} distinct observed pieces in {time.time() - t0:.2f}s')

        for size in SIZES:
            target_dir = OUT_DIR / f'{teacher_name}-{size}'
            target_dir.mkdir(parents=True, exist_ok=True)
            tok_path = target_dir / 'tokenizer.json'
            receipt_path = target_dir / 'receipt.json'

            print(f'Building {teacher_name}-{size}...')
            stats = {}
            student_doc, _ = build_teacher_closure(source_path, fit_texts, size, teacher_tok=teacher_tok, freq=freq, stats=stats)
            encoded_str = json.dumps(student_doc, ensure_ascii=False)
            tok_path.write_text(encoded_str)

            # Verification roundtrip
            stok = Tokenizer.from_file(str(tok_path))
            stok.encode_special_tokens = True
            for test_s in fit_texts[:100]:
                e = stok.encode(test_s, add_special_tokens=False)
                if stok.decode(e.ids, skip_special_tokens=False) != test_s:
                    raise ValueError(f'Roundtrip failure on {teacher_name}-{size}')

            model_sha = file_sha256(tok_path)
            receipt = {
                'teacher': teacher_name,
                'teacher_path': str(source_path),
                'teacher_sha256': file_sha256(source_path),
                'size': size,
                'tokenizer_sha256': model_sha,
                'fit_v3_sha256': file_sha256(FIT_V3_PATH),
                'merges_count': len(student_doc['model']['merges']),
                'stats': stats,
            }
            receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
            built_paths[f'{teacher_name}-{size}'] = tok_path
            print(f'Saved {teacher_name}-{size}: merges={receipt["merges_count"]}, stats={stats}')

    print('\nAll tokenizers built and verified successfully.')

    print('\n================== EVALUATION ==================')
    import e2a_align as E

    # Load E1 panel
    rows = [json.loads(line) for line in PANEL_PATH.open(encoding='utf-8')]
    total_answer_bytes = sum(len(normalize(r['answer']).encode('ascii')) for r in rows)

    panel_texts = []
    for r in rows:
        panel_texts += [normalize(r['prompt']), normalize(r['answer'])]
    panel_texts = [t for t in panel_texts if t]

    models_to_eval = {
        'p1-16K': E.STUDENTS['p1-16K'],
        'bpe-12K': E.STUDENTS['bpe-12K'],
    }
    for teacher_name in TEACHERS:
        for size in SIZES:
            models_to_eval[f'{teacher_name}-{size}'] = OUT_DIR / f'{teacher_name}-{size}/tokenizer.json'

    # Compute E1 panel bytes/token
    e1_bpt = {}
    loaded_stoks = {}
    for name, p in models_to_eval.items():
        tok = Tokenizer.from_file(str(p))
        tok.encode_special_tokens = True
        loaded_stoks[name] = tok
        tokens_count = sum(len(tok.encode(normalize(r['answer']), add_special_tokens=False).ids) for r in rows)
        e1_bpt[name] = total_answer_bytes / tokens_count
        print(f'E1 Panel: {name:20} -> {e1_bpt[name]:.4f} bytes/token (tokens={tokens_count})')

    # Run e2a_align for each teacher
    align_results = {}
    for tn, tp in TEACHERS.items():
        tt = Tokenizer.from_file(str(tp))
        tt.encode_special_tokens = True
        for sn in ['p1-16K', 'bpe-12K', f'{tn}-4096', f'{tn}-8192', f'{tn}-16384']:
            res = E.audit(tt, loaded_stoks[sn], panel_texts)
            align_results[f'{tn}|{sn}'] = res

    # Generate and print Markdown results table
    print('\n### Results Table\n')
    header = '| Teacher | Model / Size | E1 Panel (bytes/tok) | N_T / N_S | Spans / N_S | Span tok p95 (T / S) | Span classes (1:1 / 1:m / m:1 / m:m) |'
    sep = '|---|---|---:|---:|---:|---:|---:|'
    print(header)
    print(sep)

    for tn in TEACHERS:
        for sn in ['p1-16K', 'bpe-12K', f'{tn}-4096', f'{tn}-8192', f'{tn}-16384']:
            key = f'{tn}|{sn}'
            d = align_results[key]
            cls = d['classes']
            cls_str = f"{cls['1:1']}/{cls['1:many']}/{cls['many:1']}/{cls['many:many']}"
            t_p95, s_p95 = d['span_teacher_tok_p50_p95_p99'][1], d['span_student_tok_p50_p95_p99'][1]
            p95_str = f'{t_p95} / {s_p95}'
            label = sn if sn in ('p1-16K', 'bpe-12K') else f'{tn} closure {sn.split("-")[1]}'
            print(f'| {tn} | {label} | {e1_bpt[sn]:.4f} | {d["NT_over_NS"]:.4f} | {d["spans_per_student_token"]:.4f} | {p95_str} | {cls_str} |')

    # Save summary json
    summary = {
        'e1_panel_bpt': e1_bpt,
        'align_results': {k: {
            'NT_over_NS': v['NT_over_NS'],
            'spans_per_student_token': v['spans_per_student_token'],
            'span_teacher_tok_p50_p95_p99': v['span_teacher_tok_p50_p95_p99'],
            'span_student_tok_p50_p95_p99': v['span_student_tok_p50_p95_p99'],
            'classes': v['classes'],
        } for k, v in align_results.items()}
    }
    (OUT_DIR / 'RESULTS_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'\nWrote summary to {OUT_DIR / "RESULTS_SUMMARY.json"}')


if __name__ == '__main__':
    main()
