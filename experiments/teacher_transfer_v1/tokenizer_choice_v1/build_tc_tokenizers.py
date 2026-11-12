#!/usr/bin/env python3
"""Teacher-conditioned student BPE (TC4/TC8/TC16) for the non-ByteLevel teachers Gemma4 and Xing4.0.

Method: each fit_v3 text (normalised ASCII) is cut at the teacher's own token ends
(e2a_align.ends, byte-exact); the cut pieces are the BPE "words", so no learned
merge crosses a teacher token boundary. The trained merges/vocab are then placed
in the p1-16K tokenizer.json envelope (same ByteLevel pre-tokenizer/decoder,
added tokens), so the student ABI is identical to P16. Validated before write:
contiguous ids, T64 control ids 0..8 equal to p1, 256 byte bases, merge closure,
no duplicate merge, exact round trip on the E0 and E2a panels and on every ASCII
byte. Each tokenizer gets a receipt; tc_metrics.json is computed, never filled.
Run: build_tc_tokenizers.py OUT_DIR   (python with tokenizers + sentencepiece)
"""
import hashlib
import json
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import sentencepiece
import tokenizers
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, trainers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2a_align as E  # noqa: E402
from build_closure_fit import CONTROLS, FIT_V3_PATH, PANEL_PATH, byte_alphabet  # noqa: E402

P = Path('/Volumes/NVM/Tensor64-Private/working')
TEACHERS = {
    'Gemma4': P / 'teacher_tokenizers_20261110/gemma-4-26B-A4B-it.tokenizer.json',
    'Xing4.0': P / 'teacher_tokenizers_20261110/Xing4.0-29B-A4B.tokenizer.model',
}
E0_PANEL = P / 'tokenizer_eval_e0_v1/panel.jsonl'
SIZES = (4096, 8192, 16384)
SENT = '\x01'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm(t):
    return unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode('ascii')


def load_teacher(name):
    path = TEACHERS[name]
    if path.suffix == '.model':
        return sentencepiece.SentencePieceProcessor(model_file=str(path))
    t = Tokenizer.from_file(str(path))
    t.encode_special_tokens = True
    return t


def pieces(teacher, text):
    ends = E.ends(teacher, text)
    b, out, prev = text.encode(), [], 0
    for e in ends:
        out.append(b[prev:e].decode('ascii'))
        prev = e
    return out


def corpus(teacher, texts, stats):
    for t in texts:
        try:
            ps = pieces(teacher, t)
        except (ValueError, KeyError):
            stats['teacher_cut_failed'] += 1
            continue
        stats['texts_used'] += 1
        stats['teacher_pieces'] += len(ps)
        yield SENT.join(ps)


def train(teacher, texts, size, stats):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(SENT, 'removed'),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    trainer = trainers.BpeTrainer(
        vocab_size=size, min_frequency=1, show_progress=False,
        special_tokens=[AddedToken(c, special=True, normalized=False) for c in CONTROLS],
        initial_alphabet=sorted(byte_alphabet().values()))
    tok.train_from_iterator(corpus(teacher, texts, stats), trainer)
    return json.loads(tok.to_str())['model']


def envelope(model):
    doc = json.loads(E.P1_PATH.read_text())
    doc['model'] = dict(doc['model'], vocab=model['vocab'], merges=[list(m) if not isinstance(m, str) else m.split(' ', 1) for m in model['merges']])
    return doc


def validate(doc, path, panel_texts, size):
    p1 = json.loads(E.P1_PATH.read_text())
    vocab, merges = doc['model']['vocab'], doc['model']['merges']
    checks = {'contiguous_ids': sorted(vocab.values()) == list(range(len(vocab))),
              'controls_match_p1': all(vocab.get(c) == p1['model']['vocab'].get(c) for c in CONTROLS),
              'byte_bases': set(byte_alphabet().values()) <= vocab.keys(),
              'merge_closure': all(a in vocab and b in vocab and a + b in vocab for a, b in merges),
              'no_duplicate_merge': len({tuple(m) for m in merges}) == len(merges),
              'envelope_equals_p1': all(doc[k] == p1[k] for k in ('normalizer', 'pre_tokenizer', 'decoder', 'post_processor', 'added_tokens')),
              'reached_target_size': len(vocab) == size}
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    bad = 0
    for t in panel_texts + [chr(i) for i in range(1, 128)]:
        if tok.decode(tok.encode(t, add_special_tokens=False).ids, skip_special_tokens=False) != t:
            bad += 1
    checks['roundtrip_failures'] = bad
    checks['passed'] = all(v for k, v in checks.items() if k != 'roundtrip_failures') and bad == 0
    return checks


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    fit = [norm(json.loads(l)['text']) for l in FIT_V3_PATH.open(encoding='utf-8')]
    e2a_rows = [json.loads(l) for l in PANEL_PATH.open(encoding='utf-8')]
    e2a_texts = [t for t in (norm(x) for r in e2a_rows for x in (r['prompt'], r['answer'])) if t]
    e0_rows = [json.loads(l) for l in E0_PANEL.open(encoding='utf-8')]
    e0_refs = [norm(r['reference']) for r in e0_rows if norm(r['reference'])]
    ans_bytes = sum(len(norm(r['answer']).encode()) for r in e2a_rows)
    commit = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    metrics, p1 = {}, Tokenizer.from_file(str(E.P1_PATH))
    for name in TEACHERS:
        teacher = load_teacher(name)
        for size in SIZES:
            label = f'{name}_TC{size // 1024}' if size >= 8192 else f'{name}_TC4'
            d = out / f'{name}-TC{size}'
            d.mkdir(exist_ok=True)
            stats = dict(teacher_cut_failed=0, texts_used=0, teacher_pieces=0)
            t0 = time.time()
            doc = envelope(train(teacher, fit, size, stats))
            tpath = d / 'tokenizer.json'
            tpath.write_text(json.dumps(doc, ensure_ascii=False))
            checks = validate(doc, tpath, e2a_texts + e0_refs, size)
            tok = Tokenizer.from_file(str(tpath))
            tok.encode_special_tokens = True
            n_ans = sum(len(tok.encode(norm(r['answer']), add_special_tokens=False).ids) for r in e2a_rows)
            e0_ids = [tok.encode(t, add_special_tokens=False).ids for t in e0_refs]
            ids = {i for x in e0_ids for i in x}
            al = E.audit(teacher, tok, e2a_texts)
            receipt = dict(teacher=name, teacher_file=str(TEACHERS[name]), teacher_sha256=sha(TEACHERS[name]), target_size=size,
                           vocab=len(doc['model']['vocab']), merges=len(doc['model']['merges']), tokenizer_sha256=sha(tpath),
                           fit_v3_sha256=sha(FIT_V3_PATH), e2a_panel_sha256=sha(PANEL_PATH), e0_panel_sha256=sha(E0_PANEL),
                           builder=Path(__file__).name, builder_sha256=sha(__file__), repo_head=commit,
                           tokenizers=tokenizers.__version__, sentencepiece=sentencepiece.__version__,
                           train_seconds=round(time.time() - t0, 1), corpus=stats, abi_checks=checks)
            (d / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
            metrics[label] = dict(e0_bytes_per_tok=round(sum(len(t.encode()) for t in e0_refs) / sum(map(len, e0_ids)), 4),
                                  e2a_answer_bytes_per_tok=round(ans_bytes / n_ans, 4), vocab_use=round(len(ids) / (len(doc['model']['vocab']) - len(CONTROLS)), 4),
                                  vocab=len(doc['model']['vocab']), abi_passed=checks['passed'], receipt=str(d / 'receipt.json'),
                                  nt_ns=al['NT_over_NS'], spans_per_stok=al['spans_per_student_token'],
                                  span_bytes_p95=al['span_bytes_p50_p95_p99'][1],
                                  teacher_student_p95=f"{al['span_teacher_tok_p50_p95_p99'][1]}/{al['span_student_tok_p50_p95_p99'][1]}",
                                  cache_mb=round(al['cache_bytes_per_1M_student_tokens'] / 1e6, 2), classes=al['classes'])
            print(label, metrics[label]['vocab'], metrics[label]['e0_bytes_per_tok'], 'ABI', checks['passed'], flush=True)
    (out / 'tc_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
