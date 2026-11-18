"""Audit retained LFM3 projected KD against the actual D640 SFT masks and packer."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

from experiments.g2b_sft_design.posttrain.audit_lfm3_answer_boundaries import digest, ordinary
from experiments.g2b_sft_design.sft_open import load_documents, load_kd, pack_documents
from experiments.g2b_sft_design.templates import ASSISTANT, EOS, IGNORE, THINK_START, THINK_END, load_tokenizer


def label_regions(x, y):
    a = x.index(ASSISTANT)
    if x[a+1] != THINK_START:
        raise ValueError('expected retained inline think structure')
    e = x.index(THINK_END, a+2)
    result = {}
    for j, label in enumerate(y):
        if label == IGNORE:
            continue
        if j < a or (label == EOS) != (j == len(y)-1):
            raise ValueError('unexpected supervised user/control label')
        result[j] = ('terminal' if label == EOS else 'delimiters' if label in (THINK_START, THINK_END)
                     else 'think' if j < e else 'answer')
    return result


def native_bytes(ids, teacher):
    parts = [teacher.get(x) for x in ids]
    return None if any(p is None for p in parts) else b''.join(parts)


def audit(raw_path, teacher_path, records, kd_path, tokenizer_path):
    raw = {row['id']: row for row in map(json.loads, raw_path.read_text().splitlines())}
    rec = {row['record_id']: row for row in map(json.loads, records.read_text().splitlines())}
    tok = load_tokenizer(tokenizer_path)
    teacher = ordinary(teacher_path)
    docs = load_documents(records, tok)
    kd = load_kd(kd_path)
    with gzip.open(kd_path, 'rt') as f:
        if sum(1 for _ in f) != len(kd):
            raise ValueError('duplicate projected-cache document')
    if set(kd) - {d['id'] for d in docs} or len(docs) != len(rec):
        raise ValueError('unbound training documents')
    out = {'eos': Counter(), 'limit': Counter()}
    expected_pack = {}
    offset = 0
    for d in docs:
        row = rec[d['id']]
        r = raw[row['pair_id']]
        cohort = r['finish']
        done = cohort == 'eos'
        x, y = d['x'], d['y']
        if row['completion_finished'] != done or y[-1] != (EOS if done else IGNORE):
            raise ValueError('terminal label disagrees with source cohort')
        c = out[cohort]
        c['documents'] += 1
        turns = row['turns']
        body = turns[-1][1]
        think = native_bytes(r['think']['ids'], teacher)
        ans = native_bytes(r['ids'][:-1] if done else r['ids'], teacher)
        c.update(prompt_text_equal=int(turns[0] == ['user', r['prompt']]),
                 think_native_bytes_equal=int(think == body['think'].encode()),
                 answer_native_bytes_equal=int(ans == body['text'].encode()),
                 source_label_nemotron=int(row['source_family'] == 'nemotron_teacher'))
        regions = label_regions(x, y)
        c.update('supervised_' + area for area in regions.values())
        prior = -1
        for j, ids, probs in kd.get(d['id'], []):
            if not prior < j < len(y) or len(set(ids)) != len(ids) or len(ids) != len(probs):
                raise ValueError('invalid/duplicate projected row')
            if not all(0 <= k < tok.get_vocab_size() for k in ids) or not all(
                    math.isfinite(v) and v >= 0 for v in probs) or not sum(probs) > 0:
                raise ValueError('invalid projected mass')
            prior = j
            area = regions.get(j)
            if area is None:
                c['projected_masked'] += 1
                continue
            c['projected_' + area] += 1
            if EOS in ids:
                c['eos_candidate_' + area] += 1
            if area != 'terminal' and EOS in ids:
                raise ValueError('EOS KD target inside answer')
            expected_pack[offset+j] = (ids, probs)
        offset += len(x)+1
    packing = {}
    for seq in (128, 512):
        # Repeat actual packer on archive order; not a claim about split or runtime schedule.
        windows, packed = pack_documents(docs, kd, seq, 0, 'audit')
        stream_y = [v for d in docs for v in (*d['y'], IGNORE)]
        starts = [a for a in range(0, len(stream_y), seq) if any(v != IGNORE for v in stream_y[a:a+seq])]
        if len(starts) != len(windows):
            raise ValueError('unexpected packed window count')
        actual = {base+j: (ids, probs) for w, base in zip(windows, starts)
                  for j, ids, probs in packed.get(w['id'], [])}
        if actual != expected_pack:
            raise ValueError('packed KD supervision changed absolute alignment')
        packing[seq] = {'windows': len(windows), 'projected_rows_preserved': len(actual)}
    return {'cohorts': out, 'archived_order_pack': packing, 'hashes': {
        k: digest(p) for k, p in (('raw', raw_path), ('teacher', teacher_path), ('records', records),
                                 ('projected', kd_path), ('student', tokenizer_path))}}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ('raw', 'teacher', 'records', 'kd', 'student'):
        ap.add_argument('--'+k, type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(audit(a.raw, a.teacher, a.records, a.kd, a.student), sort_keys=True, indent=2))
