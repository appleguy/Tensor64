#!/usr/bin/env python3
"""Build missing ByteLevel closure fits and measure the per-teacher tokenizer slice."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'teacher_transfer_v1/tokenizer_choice_v1'))
from build_closure_fit import build_teacher_closure, normalize
import e2a_align as E2A
from choice import byte_alphabet

VAULT = Path('/Volumes/Vault/Agentic/Tensor64/working')
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working')
FIT = VAULT / 'tokenizer_choice_v3/fit_v3.jsonl'
E0 = PRIVATE / 'tokenizer_eval_e0_v1/panel.jsonl'
E2A_PANEL = VAULT / 'tokenizer_choice_v2/lockbox.jsonl'
OUT_DIR = PRIVATE / 'tokenizer_choice_v4'
OUT_JSON = OUT_DIR / 'per_teacher_pass_20261111.json'
SIZES = (4096, 8192, 16384)
BYTE_BASES = set(byte_alphabet().values())
CONTROL_COUNT = 9

TEACHERS = {
    'Ling3.0': {
        'path': PRIVATE / 'teacher_tokenizers_20261110/Ling-3.0-tiny.tokenizer.json',
        'sha256': '40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60',
        'kind': 'json', 'sizes': SIZES,
    },
    'Gemma4': {
        'path': PRIVATE / 'teacher_tokenizers_20261110/gemma-4-26B-A4B-it.tokenizer.json',
        'sha256': 'cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f',
        'kind': 'json', 'sizes': (),
    },
    'Xing4.0': {
        'path': PRIVATE / 'teacher_tokenizers_20261110/Xing4.0-29B-A4B.tokenizer.model',
        'sha256': 'fdcbbfdf8655a2e8b8a9fe478de0e9347e857c9b043f9752d04ed660286c3ac5',
        'kind': 'sentencepiece', 'sizes': (),
    },
    'Granite4.1-3B': {
        # This byte-identical local file is pinned in MANIFEST.md as the 3B tokenizer.
        'path': VAULT / 'training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/downloads/granite-4.1-8b-base/tokenizer.json',
        'sha256': 'e2bad66439538cb4d5a7580680932432ed9ece9d3b8577e675512bdf11599253',
        'kind': 'json', 'sizes': SIZES,
    },
    'LFM2.5': {
        'path': PRIVATE / 'teacher_instruction_transfer_20261101/lfm-post/tokenizer.json',
        'sha256': '695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41',
        'kind': 'json', 'sizes': SIZES,
    },
    'Mellum2': {
        'path': PRIVATE / 'teacher_tokenizers_20261110/Mellum2-12B-A2.5B-Instruct.tokenizer.json',
        'sha256': '58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a',
        'kind': 'json', 'sizes': SIZES,
    },
}

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_hf(path):
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    return tok


def source_metadata(name, spec):
    path = spec['path']
    if sha256(path) != spec['sha256']:
        raise ValueError(f'{name}: source tokenizer SHA mismatch: {path}')
    if spec['kind'] == 'sentencepiece':
        import sentencepiece as spm
        from sentencepiece import sentencepiece_model_pb2 as spm_pb
        tok = spm.SentencePieceProcessor(model_file=str(path))
        proto = spm_pb.ModelProto()
        proto.ParseFromString(path.read_bytes())
        trainer, normalizer = proto.trainer_spec, proto.normalizer_spec
        return tok, {
            'file': str(path), 'sha256': spec['sha256'],
            'family': f'SentencePiece model_type={trainer.model_type}',
            'model_type': trainer.model_type,
            'piece_count': tok.get_piece_size(),
            'byte_fallback_pieces': sum(tok.is_byte(i) for i in range(tok.get_piece_size())),
            'byte_fallback': trainer.byte_fallback,
            'normalizer': {
                'name': normalizer.name,
                'add_dummy_prefix': normalizer.add_dummy_prefix,
                'remove_extra_whitespaces': normalizer.remove_extra_whitespaces,
                'escape_whitespaces': normalizer.escape_whitespaces,
            },
            'special_ids': {'unk': tok.unk_id(), 'bos': tok.bos_id(), 'eos': tok.eos_id()},
            'bytelevel_alphabet_256': False,
            'builder_compatible': False,
            'incompatibility': 'SentencePiece BPE ModelProto with dummy-prefix and escaped-whitespace semantics; current builder accepts HF ByteLevel BPE JSON only.',
        }

    doc = json.loads(path.read_text(encoding='utf-8'))
    model = doc['model']
    pre = doc.get('pre_tokenizer') or {}
    pre_json = json.dumps(pre, ensure_ascii=False)
    bytelevel = 'ByteLevel' in pre_json
    byte_bases = model.get('type') == 'BPE' and BYTE_BASES <= model.get('vocab', {}).keys()
    matching = model.get('type') == 'BPE' and bytelevel and byte_bases
    meta = {
        'file': str(path), 'sha256': spec['sha256'],
        'family': 'ByteLevel BPE' if matching else 'HF BPE, non-ByteLevel',
        'vocab_size': len(model.get('vocab', {})),
        'merge_count': len(model.get('merges', [])),
        'normalizer': doc.get('normalizer'),
        'pre_tokenizer': pre,
        'decoder': doc.get('decoder'),
        'special_ids_first_12': [
            {'id': x['id'], 'content': x['content']}
            for x in doc.get('added_tokens', []) if x.get('special', False)
        ][:12],
        'bytelevel_alphabet_256': bool(byte_bases),
        'builder_compatible': bool(matching),
    }
    if name == 'Gemma4':
        meta['incompatibility'] = 'Normalizer replaces spaces with U+2581 and the pre-tokenizer splits on spaces; no ByteLevel byte alphabet, so its source merges do not map to the normalized-ASCII ByteLevel ABI.'
    tok = load_hf(path)
    return tok, meta


def load_fit_texts():
    if sha256(FIT) != 'b76ef8044a1cd82d889ade66f0cdaed134b13cec0bfec87e7a0ac23217e3f88c':
        raise ValueError('fit_v3 SHA mismatch')
    with FIT.open(encoding='utf-8') as stream:
        return [normalize(json.loads(line)['text']) for line in stream]


def build_granite_if_missing(fit_texts):
    source = TEACHERS['Granite4.1-3B']['path']
    teacher_sha = TEACHERS['Granite4.1-3B']['sha256']
    source_tok = load_hf(source)
    source_doc = json.loads(source.read_text(encoding='utf-8'))
    specials = {x['content'] for x in source_doc.get('added_tokens', [])}
    freq = Counter(
        piece for text in fit_texts
        for piece in source_tok.encode(text, add_special_tokens=False).tokens
        if piece not in specials
    )
    fit_sha = sha256(FIT)
    paths = {}
    for size in SIZES:
        dest = OUT_DIR / f'Granite4.1-{size}'
        tok_path, receipt_path = dest / 'tokenizer.json', dest / 'receipt.json'
        if tok_path.exists() or receipt_path.exists():
            if not tok_path.exists() or not receipt_path.exists():
                raise FileExistsError(f'incomplete Granite candidate preserved: {dest}')
            receipt = json.loads(receipt_path.read_text())
            if (receipt.get('teacher_sha256') != teacher_sha
                    or receipt.get('fit_v3_sha256') != fit_sha
                    or receipt.get('size') != size
                    or receipt.get('tokenizer_sha256') != sha256(tok_path)):
                raise ValueError(f'Granite candidate receipt mismatch: {dest}')
        else:
            dest.mkdir(parents=True)
            stats = {}
            doc, _ = build_teacher_closure(
                source, fit_texts, size, teacher_tok=source_tok, freq=freq, stats=stats)
            tok_path.write_text(json.dumps(doc, ensure_ascii=False), encoding='utf-8')
            receipt = {
                'teacher': 'Granite4.1-3B', 'teacher_path': str(source),
                'teacher_sha256': teacher_sha, 'size': size,
                'tokenizer_sha256': sha256(tok_path), 'fit_v3_sha256': fit_sha,
                'merges_count': len(doc['model']['merges']), 'stats': stats,
            }
            receipt_path.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        paths[size] = tok_path
    return paths


def verify_student(path, texts, expected_size=None):
    tok = load_hf(path)
    size = tok.get_vocab_size()
    if expected_size and size != expected_size:
        raise ValueError(f'{path}: vocab {size}, expected {expected_size}')
    control_ids = [tok.token_to_id(f'<|t64_{name}|>') for name in
                   ('bos', 'eos', 'eot', 'pad', 'system', 'user', 'assistant', 'think_start', 'think_end')]
    if control_ids != list(range(CONTROL_COUNT)):
        raise ValueError(f'{path}: student control ABI mismatch: {control_ids}')
    for text in texts:
        enc = tok.encode(text, add_special_tokens=False)
        if tok.decode(enc.ids, skip_special_tokens=False) != text:
            raise ValueError(f'{path}: roundtrip failed: {text[:80]!r}')
        if any(i < CONTROL_COUNT for i in enc.ids):
            raise ValueError(f'{path}: ordinary text emitted a control id')
    return tok


def encode_text(tok, kind, text):
    if kind == 'sentencepiece':
        ids = tok.encode(text, out_type=int)
        return ids, tok.decode(ids), tok.unk_id()
    enc = tok.encode(text, add_special_tokens=False)
    unk = tok.get_vocab().get('<unk>')
    return enc.ids, tok.decode(enc.ids, skip_special_tokens=False), unk


def e1_metrics(tok, kind, rows, vocab_size, control_ids=range(CONTROL_COUNT)):
    answer_bytes = answer_tokens = 0
    seen, total_bytes, recovered_bytes, unknown = set(), 0, 0, 0
    controls = set(control_ids)
    for row in rows:
        text = normalize(row['reference'])
        ids, decoded, unk_id = encode_text(tok, kind, text)
        nbytes = len(text.encode('ascii'))
        answer_bytes += nbytes
        answer_tokens += len(ids)
        total_bytes += nbytes
        if decoded == text:
            recovered_bytes += nbytes
        if unk_id is not None:
            unknown += sum(i == unk_id for i in ids)
        seen.update(i for i in ids if i not in controls)
    usable = max(1, vocab_size - len(controls))
    return {
        'dev_rows': len(rows), 'answer_bytes': answer_bytes,
        'answer_tokens': answer_tokens, 'bytes_per_token': answer_bytes / answer_tokens,
        'vocab_size': vocab_size, 'distinct_regular_ids_used': len(seen),
        'vocab_utilization': len(seen) / usable,
        'byte_roundtrip_coverage': recovered_bytes / total_bytes if total_bytes else 1.0,
        'unknown_piece_count': unknown,
    }


def load_e2a_teacher(spec):
    if spec['kind'] == 'sentencepiece':
        import sentencepiece as spm
        return spm.SentencePieceProcessor(model_file=str(spec['path']))
    return load_hf(spec['path'])


def read_texts(path, answer_key):
    rows = [json.loads(line) for line in path.open(encoding='utf-8')]
    texts = []
    for row in rows:
        texts.extend((normalize(row['prompt']), normalize(row[answer_key])))
    return [t for t in texts if t]


def main():
    if OUT_JSON.exists():
        raise FileExistsError(f'preserving existing output: {OUT_JSON}')
    print(f'Loading pinned fit corpus: {FIT}', flush=True)
    fit_texts = load_fit_texts()
    print(f'Loaded {len(fit_texts)} fit rows; validating E0 and E2a panels', flush=True)
    e0_rows = [json.loads(line) for line in E0.open(encoding='utf-8')]
    if sha256(E0) != '374105850a24c9054cf7171ad20f79693ae578a8dfa963f0ecdaa5473bac74d2':
        raise ValueError('E0 panel SHA mismatch')
    e0_dev = [r for r in e0_rows if r['split'] == 'dev']
    if len(e0_dev) != 932:
        raise ValueError(f'E0 dev row count changed: {len(e0_dev)}')
    e1_texts = [normalize(r[k]) for r in e0_dev for k in ('prompt', 'reference')]
    e2a_texts = read_texts(E2A_PANEL, 'answer')
    if sha256(E2A_PANEL) != '3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957':
        raise ValueError('E2a panel SHA mismatch')
    if len(e2a_texts) != 2214:
        raise ValueError(f'E2a panel text count changed: {len(e2a_texts)}')

    print('Building/verifying Granite C4/C8/C16 with the existing closure-fit builder', flush=True)
    granite_paths = build_granite_if_missing(fit_texts)
    # Re-check all closure receipts against the pinned input and teacher.
    closure_paths = {}
    for name, spec in TEACHERS.items():
        if not spec['sizes']:
            continue
        if name == 'Granite4.1-3B':
            closure_paths[name] = granite_paths
            continue
        closure_paths[name] = {}
        for size in SIZES:
            path = OUT_DIR / f'{name}-{size}' / 'tokenizer.json'
            receipt = json.loads((path.parent / 'receipt.json').read_text())
            if (receipt.get('teacher_sha256') != spec['sha256']
                    or receipt.get('fit_v3_sha256') != sha256(FIT)
                    or receipt.get('size') != size
                    or receipt.get('tokenizer_sha256') != sha256(path)):
                raise ValueError(f'{name}-{size}: closure-fit provenance mismatch')
            closure_paths[name][size] = path

    # Common baselines for teachers without a valid source-structure build.
    p16 = ROOT / 'experiments/g2b_tokenizer/p1_v1/tokenizer.json'
    if not p16.exists():
        p16 = ROOT / 'g2b_tokenizer/p1_v1/tokenizer.json'
    i12 = VAULT / 'tokenizer_choice_v3/bpe-12288/tokenizer.json'
    baseline_paths = {'P16': p16, 'I12': i12}
    baseline_tokens = {name: verify_student(path, e1_texts) for name, path in baseline_paths.items()}

    results = {
        'fit_v3': {'path': str(FIT), 'sha256': sha256(FIT), 'rows': len(fit_texts)},
        'e0_dev': {'path': str(E0), 'panel_sha256': sha256(E0), 'rows': len(e0_dev)},
        'e2a_panel': {'path': str(E2A_PANEL), 'texts': len(e2a_texts)},
        'teachers': {},
    }
    print('Computing E1 dev metrics and E2a alignments for all six teachers', flush=True)
    for name, spec in TEACHERS.items():
        teacher, metadata = source_metadata(name, spec)
        result = {'source': metadata, 'e1': {}, 'e2a': {}}
        student_paths = {}
        if name in closure_paths:
            for size, path in closure_paths[name].items():
                tok = verify_student(path, e1_texts, size)
                student_paths[f'C{size // 1024}'] = (tok, path)
        else:
            for baseline_name, tok in baseline_tokens.items():
                student_paths[baseline_name] = (tok, baseline_paths[baseline_name])

        if spec['kind'] == 'sentencepiece':
            native_vocab = teacher.get_piece_size()
            native_controls = {teacher.unk_id(), teacher.bos_id(), teacher.eos_id()}
        else:
            native_vocab = teacher.get_vocab_size()
            native_controls = {x['id'] for x in json.loads(spec['path'].read_text()).get('added_tokens', []) if x.get('special', False)}
        result['e1']['native_teacher'] = e1_metrics(
            teacher, spec['kind'], e0_dev, native_vocab, native_controls)
        for student_name, (student, path) in student_paths.items():
            result['e1'][student_name] = e1_metrics(
                student, 'json', e0_dev, student.get_vocab_size())
            align = E2A.audit(teacher, student, e2a_texts)
            result['e2a'][student_name] = {
                'student_sha256': sha256(path), **align,
            }
        results['teachers'][name] = result

    OUT_JSON.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(f'WROTE {OUT_JSON}')
    print('teacher,candidate,bpt,vocab_utilization_pct,roundtrip_pct,NT_over_NS,spans_per_student_token,student_p95,cache_bytes_per_1M')
    for name, result in results['teachers'].items():
        for candidate, e1 in result['e1'].items():
            if candidate == 'native_teacher':
                continue
            e2 = result['e2a'][candidate]
            p95 = e2['span_student_tok_p50_p95_p99'][1]
            print(f"{name},{candidate},{e1['bytes_per_token']:.4f},{100*e1['vocab_utilization']:.2f},{100*e1['byte_roundtrip_coverage']:.2f},{e2['NT_over_NS']:.4f},{e2['spans_per_student_token']:.4f},{p95},{e2['cache_bytes_per_1M_student_tokens']}")
        native = result['e1']['native_teacher']
        print(f"{name},native_teacher,{native['bytes_per_token']:.4f},{100*native['vocab_utilization']:.2f},{100*native['byte_roundtrip_coverage']:.2f},,,,")


if __name__ == '__main__':
    main()
