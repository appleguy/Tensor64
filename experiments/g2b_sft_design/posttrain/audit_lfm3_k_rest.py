"""CPU-only nested-K censoring audit of the pinned historical LFM3/D640 slice.

The event is the first byte of the next native token, with a separate bucket
for specials/unknown IDs. This is not the first byte of eventual text, a
student-token distribution, an EOS mapping, or instruction-context evidence.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.g2b_sft_design.posttrain.audit_lfm3_kd_smoke import unpack
from experiments.g2b_sft_design.posttrain.build_kd_on_lfm3 import supervised_starts, vocab_bytes
from experiments.g2b_sft_design.templates import IGNORE, EOS, chat, load_tokenizer

POSTTRAIN = Path(__file__).resolve().parent
BASELINE = POSTTRAIN.parent/'retro_run/d640/lfm3_projected_kd_smoke.json'
OTHER = 256
KS = (1, 4, 8, 16, 32)


def byte_map(tok_path):
    tok = json.loads(tok_path.read_text())
    specials = {t['id'] for t in tok['added_tokens'] if t['special']}
    return {i: val for i, val in vocab_bytes(tok_path, 'audit').items() if val and i not in specials}


def fp16_bounds(lp):
    """Bracket probabilities under nearest rounding of saved log-softmax."""
    x = lp.astype(np.float64)
    below = np.nextafter(lp, np.float16(-np.inf)).astype(np.float64)
    above = np.nextafter(lp, np.float16(np.inf)).astype(np.float64)
    return np.exp((below+x)*.5), np.exp(np.minimum((above+x)*.5, 0))


def analyze(top, lp, actual_byte, labels, global_counts, student_has, k):
    ids, logp = top[:, :k], lp[:, :k]
    events = labels[ids]
    low_p, high_p = fp16_bounds(logp)
    p = np.exp(logp.astype(np.float64))
    n = len(ids)
    rows = np.arange(n)[:, None]
    listed_lo, listed_hi, listed_mid = (np.zeros((n, 257)) for _ in range(3))
    np.add.at(listed_lo, (rows, events), low_p)
    np.add.at(listed_hi, (rows, events), high_p)
    np.add.at(listed_mid, (rows, events), p)
    captured = p.sum(1)
    if np.any(low_p.sum(1) > 1 + 1e-6):
        raise ValueError('saved rows incompatible with normalized top-K')
    tail_max = np.maximum(0, 1-low_p.sum(1))
    tail_min = np.maximum(0, 1-high_p.sum(1))
    outside_counts = np.broadcast_to(global_counts, (n, 257)).copy()
    np.add.at(outside_counts, (rows, events), -1)
    if np.any(outside_counts[:, :OTHER] < 0):
        raise ValueError('listed ordinary IDs exceed native tokenizer support')
    # Any omitted token's p is at most the rounded upper edge of the Kth p.
    # An unbound scorer vocabulary suffix may put arbitrary mass in OTHER;
    # do not use known-token cardinality to bound that event.
    capacity = outside_counts * high_p[:, -1, None]
    capacity[:, OTHER] = tail_max
    residual_hi = np.minimum(capacity, tail_max[:, None])
    residual_lo = np.maximum(0, tail_min[:, None] - (capacity.sum(1)[:, None]-capacity))
    event_lo = listed_lo+residual_lo
    event_hi = np.minimum(1, listed_hi+residual_hi)
    winner = listed_mid.argmax(1)
    rr = np.arange(n)
    others = event_hi.copy()
    others[rr, winner] = -1
    certain = event_lo[rr, winner] > others.max(1)
    winner_right = winner == actual_byte
    cache_support = (listed_lo > 0) & student_has[None, :]
    # This is an upper bound on omitted teacher mass whose byte event
    # overlaps a represented event, not a target for a student REST bucket.
    tail_can_overlap = np.minimum(tail_max, (residual_hi*cache_support).sum(1))
    exact_next_event_listed = listed_lo[rr, actual_byte] > 0
    avg = lambda x: round(float(np.mean(x)), 6)
    return dict(
        aligned_rows=n, captured_mass_mean=avg(captured),
        captured_mass_p05=round(float(np.quantile(captured,.05)),6),
        listed_byte_mass_mean=avg(listed_mid[:, :OTHER].sum(1)),
        observed_byte_in_list_count=int(exact_next_event_listed.sum()),
        listed_argmax_correct_count=int(winner_right.sum()),
        robust_argmax_count=int(certain.sum()),
        robust_argmax_correct_count=int((certain & winner_right).sum()),
        possible_tail_overlap_positive_count=int((tail_can_overlap > 1e-8).sum()),
        possible_tail_overlap_upper_mean=avg(tail_can_overlap),
        observed_byte_interval_width_mean=avg((event_hi-event_lo)[rr, actual_byte]),
        observed_byte_interval_width_p95=round(float(np.quantile((event_hi-event_lo)[rr, actual_byte],.95)),6),
    )


def audit(sample, teacher_path, student_path):
    tv, sv = byte_map(teacher_path), byte_map(student_path)
    student = load_tokenizer(student_path)
    teacher_doc = json.loads(teacher_path.read_bytes())
    model_ids = set(teacher_doc['model']['vocab'].values())
    ids_bound = model_ids | {t['id'] for t in teacher_doc['added_tokens']}
    if ids_bound != set(range(max(ids_bound)+1)):
        raise ValueError('native tokenizer IDs not contiguous')
    labels = np.full(max(ids_bound)+1, OTHER, dtype=np.int32)
    for i, b in tv.items():
        labels[i] = b[0]
    global_counts = np.bincount(labels, minlength=257)
    student_has = np.bincount([b[0] for b in sv.values()], minlength=257) > 0
    totals = dict(documents=0, teacher_text_starts=0, student_text_starts=0, ce_eos=0)
    aligned_top, aligned_lp, actual = [], [], []
    for item in sample:
        _, tids, top, lp = unpack(item)
        if np.any(top < 0) or np.any(top >= len(labels)) or not np.isfinite(lp).all() or (lp > 0).any():
            raise ValueError('invalid listed native top-K data')
        if (lp[:, 1:] > lp[:, :-1]).any() or np.any(np.diff(np.sort(top,axis=1),axis=1) == 0):
            raise ValueError('native top-K duplicate or rank mismatch')
        record = json.loads(item['record'])
        turns = record['turns']
        if turns[0] != ['user',''] or len(turns) != 2:
            raise ValueError('not the historical continuation objective')
        x,y = chat(student, turns)
        if not record['completion_finished']:
            y[-1] = IGNORE
        student_starts = {offset: j for offset, j, _ in supervised_starts(x,y,sv)}
        student_text = b''.join(sv[y[j]] for j in student_starts.values())
        teacher_starts, off = {}, 0
        teacher_parts = []
        for j,tid in enumerate(tids):
            if piece := tv.get(tid):
                teacher_starts[off] = j
                teacher_parts.append(piece)
                off += len(piece)
        if b''.join(teacher_parts) != student_text or student_text != turns[-1][1].encode():
            raise ValueError('historical stream byte parity failure')
        totals['documents'] += 1
        totals['teacher_text_starts'] += len(teacher_starts)
        totals['student_text_starts'] += len(student_starts)
        totals['ce_eos'] += y[-1] == EOS
        for off in sorted(student_starts.keys() & teacher_starts.keys()):
            j = teacher_starts[off]
            aligned_top.append(top[j])
            aligned_lp.append(lp[j])
            actual.append(student_text[off])
    arr = np.stack(aligned_top), np.stack(aligned_lp), np.array(actual)
    return dict(scope='historical FineWeb continuation only; no instruction, EOS KD or learned outcome',
                denominators=totals, both_tokenizers_cover_all_ordinary_byte_events=bool(
                    student_has[:OTHER].all() and (global_counts[:OTHER]>0).all()),
                rows={str(k):analyze(*arr, labels, global_counts, student_has, k) for k in KS})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('sample','teacher','student'):
        p.add_argument(name, type=Path)
    a=p.parse_args()
    pins = {name:sha256(getattr(a,name).read_bytes()).hexdigest() for name in ('sample','teacher','student')}
    prior = json.loads(BASELINE.read_text())
    if pins != prior['input_sha256']:
        raise ValueError('not the exact previously audited 20-document slice')
    r = audit(json.loads(a.sample.read_bytes()),a.teacher,a.student)
    if r['rows']['32']['aligned_rows'] != prior['counts']['byte_grounded_start_intersection']:
        raise ValueError('shared boundary denominator changed')
    print(json.dumps(dict(input_sha256=pins,**r),sort_keys=True,indent=2))


if __name__ == '__main__':
    main()
