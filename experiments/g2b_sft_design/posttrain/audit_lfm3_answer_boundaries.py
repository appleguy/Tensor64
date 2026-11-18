"""Read-only, same-answer comparison of LFM3 K32 rows and 2K/4K/8K student starts.

Byte-surface coverage is not equality of autoregressive events, teacher context
parity, cleaned-record SFT coverage, or evidence of a learned tokenizer winner.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import tokenizers

from experiments.g2b_sft_design.posttrain.build_kd_on_lfm3 import byte_decoder
from experiments.g2b_sft_design.templates import load_tokenizer

EOS = 124900


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ordinary(path):
    doc = json.loads(path.read_bytes())
    decoder = byte_decoder()
    special = {t['id'] for t in doc['added_tokens'] if t['special']}
    return {i: bytes(decoder[c] for c in s) for s, i in doc['model']['vocab'].items()
            if s and i not in special and all(c in decoder for c in s)}


def starts(parts):
    offset = 0
    out = {}
    for i, part in enumerate(parts):
        if not part:
            raise ValueError('empty ordinary token piece')
        out[offset] = i
        offset += len(part)
    return out


def score(doc, teacher, students, out):
    done = doc['finish'] == 'eos'
    if doc['finish'] not in ('eos', 'limit') or doc['answer_mode'] != 'span':
        raise ValueError('invalid answer cohort')
    cohort = out[doc['finish']]
    source = cohort['source']
    ids = doc['ids']
    i, lp = map(np.asarray, doc['top'])
    if (not ids or (ids[-1] == EOS) != done or i.shape != (len(ids), 32)
            or i.dtype.kind not in 'iu' or lp.shape != i.shape or not np.isfinite(lp).all()
            or np.any(i < 0) or np.any(i >= 128000) or np.any(np.diff(lp, axis=1) > 0)
            or np.any(np.diff(np.sort(i, axis=1), axis=1) == 0)):
        raise ValueError('malformed native answer rows')
    probabilities = np.exp(lp)
    totals = probabilities.sum(axis=1)
    if np.any(totals > 1.0001):
        raise ValueError('saved candidate mass incompatible with approximate log-probabilities')
    source.update(documents=1, saved_rows=len(ids), saved_mass_over_one=int((totals > 1).sum()))
    # Only repair small numerical overshoot in these descriptive estimates.
    probabilities /= np.maximum(totals, 1)[:, None]
    pieces = [teacher.get(x) for x in (ids[:-1] if done else ids)]
    if any(p is None for p in pieces):
        source['ordinary_bind_failed'] += 1
        return
    raw = doc['answer'].encode()
    if b''.join(pieces) != raw:
        source['answer_bytes_mismatch'] += 1
        return
    tt = starts(pieces)
    source.update(bound_documents=1, bound_text_rows=len(tt), bound_answer_bytes=len(raw))
    if done:
        q = i[-1] == EOS
        source.update(bound_eos_rows=1, eos_in_top32=int(q.any()), eos_top1=int(q[0]),
                      listed_eos_mass=float(probabilities[-1, q].sum()))
    for key, (tok, vocab) in students.items():
        sp = [vocab.get(k) for k in tok.encode(doc['answer'], add_special_tokens=False).ids]
        if any(p is None for p in sp) or b''.join(sp) != raw:
            raise ValueError(f'non-lossless student tokenizer: {key}')
        st = starts(sp)
        common = tt.keys() & st.keys()
        c = cohort[key]
        c.update(student_text_positions=len(st), teacher_text_positions=len(tt),
                 shared_text_starts=len(common), student_only_starts=len(st.keys() - tt.keys()),
                 teacher_only_starts=len(tt.keys() - st.keys()),
                 shared_inside_utf8_codepoint=sum(raw[b] & 0xc0 == 0x80 for b in common))
        for b in sorted(common):
            j, s = tt[b], sp[st[b]]
            terms = [(teacher.get(k), prob) for k, prob in zip(i[j], probabilities[j])]
            captured = float(probabilities[j].sum())
            equal = sum(float(p) for blob, p in terms if blob == s)
            first = sum(float(p) for blob, p in terms if blob and blob[0] == raw[b])
            unsupported = sum(float(p) for blob, p in terms if not blob)
            c.update(equal_piece_listed=int(equal > 0), first_byte_listed=int(first > 0),
                     captured_mass_sum=captured, equal_piece_mass_sum=equal,
                     first_byte_mass_sum=first, unclassified_listed_mass_sum=unsupported,
                     uncaptured_mass_sum=max(0., 1 - captured))


def audit(answer, teacher_path, student_paths):
    teacher = ordinary(teacher_path)
    if EOS in teacher:
        raise ValueError('terminal control cannot be an ordinary byte emitter')
    students = {k: (load_tokenizer(p), ordinary(p)) for k, p in student_paths.items()}
    out = {finish: {k: Counter() for k in ('source', *students)} for finish in ('eos', 'limit')}
    seen = set()
    h = sha256()
    with answer.open('rb') as f:
        for line in f:
            h.update(line)
            doc = json.loads(line)
            if doc['id'] in seen:
                raise ValueError('duplicate answer ID')
            seen.add(doc['id'])
            score(doc, teacher, students, out)
    for c in out.values():
        src = c['source']
        if src['bound_eos_rows']:
            src['mean_listed_eos_mass'] = round(src.pop('listed_eos_mass') / src['bound_eos_rows'], 8)
        for key in students:
            row = c[key]
            n = row['shared_text_starts']
            for k in list(row):
                if k.endswith('_mass_sum'):
                    row['mean_' + k.removesuffix('_sum')] = round(row.pop(k) / n, 8)
    return dict(answer_sha256=h.hexdigest(), teacher_sha256=digest(teacher_path),
                student_sha256={k: digest(p) for k, p in student_paths.items()},
                tokenizers_version=tokenizers.__version__, cohorts=out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--answer', required=True, type=Path)
    ap.add_argument('--teacher', required=True, type=Path)
    ap.add_argument('--student', required=True, nargs='+', type=Path)
    a = ap.parse_args()
    print(json.dumps(audit(a.answer, a.teacher, {p.parent.name: p for p in a.student}),
                     sort_keys=True, indent=2))
