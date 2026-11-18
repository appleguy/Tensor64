"""Audit a private 20-document extract of the historical D640/LFM3 KD artifact on CPU."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

import numpy as np
from tokenizers import Tokenizer

from experiments.g2b_sft_design.posttrain.build_kd_on_lfm3 import supervised_starts, vocab_bytes
from experiments.g2b_sft_design.sft_open import kd_targets
from experiments.g2b_sft_design.templates import EOS, IGNORE, chat, load_tokenizer


def grounded_offsets(teacher, student, expected, t_starts, s_starts):
    """An equal offset is not evidence of matching prefix bytes."""
    return t_starts.keys() & s_starts.keys() if teacher == student == expected else set()


def unpack(entry):
    blob = base64.b64decode(entry['blob'], validate=True)
    li, n = struct.unpack_from('<II', blob)
    at = 8 + li
    if blob[8:at].decode() != entry['id'] or len(blob) != at + n * 196 or not 0 < n <= 2048:
        raise ValueError('invalid shard record')
    ids = np.frombuffer(blob, '<i4', n, at).tolist()
    top = np.frombuffer(blob, '<i4', n * 32, at + n * 4).reshape(n, 32)
    lp = np.frombuffer(blob, '<f2', n * 32, at + n * 132).reshape(n, 32)
    return blob, ids, top, lp


def review(entries, teacher_path, student_path):
    teacher = Tokenizer.from_file(str(teacher_path))
    student = load_tokenizer(student_path)
    tv = vocab_bytes(teacher_path, 'teacher')
    sv = vocab_bytes(student_path, 'student')
    reverse = {b: i for i, b in sv.items()}
    controls = {i for i, t in student.get_added_tokens_decoder().items() if t.special}
    count, masses, inputs = Counter(), [], []
    for key in ("student_ce_eos_labels", "teacher_non_vocab_targets"):
        count[key] = 0
    for entry in entries:
        rid = entry['id']
        blob, tids, top, lp = unpack(entry)
        record, cache = json.loads(entry['record']), json.loads(entry['cache'])
        turns = record['turns']
        if rid != record['record_id'] or rid != cache['id'] or turns[0] != ['user', ''] or len(turns) != 2:
            raise ValueError('wrong historical pair or objective')
        text = turns[1][1]
        x, y = chat(student, turns)
        if not record['completion_finished']:
            y[-1] = IGNORE
        s_starts = {offset: yi for offset, yi, _ in supervised_starts(x, y, sv)}
        s_body = b''.join(sv[y[yi]] for yi in s_starts.values())
        t_starts, parts, offset = {}, [], 0
        for j, tid in enumerate(tids):
            if b := tv.get(tid):
                t_starts[offset] = j
                parts.append(b)
                offset += len(b)
            else:
                count['teacher_non_vocab_targets'] += 1
        t_body = b''.join(parts)
        count['docs'] += 1
        count['teacher_decode_equal'] += teacher.decode(tids) == text
        count['teacher_student_serialized_bytes_equal'] += t_body == s_body == text.encode()
        count['teacher_text_starts'] += len(t_starts)
        count['student_text_starts'] += len(s_starts)
        count['student_ce_eos_labels'] += y[-1] == EOS
        grounded = grounded_offsets(t_body, s_body, text.encode(), t_starts, s_starts)
        count['byte_grounded_start_intersection'] += len(grounded)
        expected = []
        for offset in sorted(t_starts.keys() & s_starts.keys()):
            yi, j = s_starts[offset], t_starts[offset]
            projected = {}
            wt = [math.exp(float(p)) for p in lp[j]]
            if not all(math.isfinite(p) and 0 <= p <= 1 for p in wt) or len(set(top[j])) != 32:
                raise ValueError('invalid top32 probabilities or IDs')
            for tid, p in zip(top[j], wt):
                sid = reverse.get(tv.get(int(tid)))
                if sid is not None:
                    projected[sid] = projected.get(sid, 0) + p
            count['offset_intersection'] += 1
            count['teacher_exact_next_token_in_top32'] += tids[j] in top[j]
            count['candidate_slots'] += len(wt)
            count['projected_slots'] += len(projected)
            count['student_exact_target_in_projection'] += y[yi] in projected
            if projected:
                expected.append([yi, list(projected), list(projected.values())])
                masses.append((sum(wt), sum(projected.values())))
        retained = cache['kd']
        if len(expected) != len(retained) or any(
            (yi, ids) != (ryi, rids) or len(probs) != len(rprobs)
            or not all(math.isclose(p, q, rel_tol=1e-14, abs_tol=0)
                       for p, q in zip(probs, rprobs))
            for (yi, ids, probs), (ryi, rids, rprobs) in zip(expected, retained)
        ):
            raise ValueError('retained cache row differs beyond float64 libm rounding')
        count['historical_cache_rows_reproduced'] += len(expected)
        grounded_y = {s_starts[o] for o in grounded}
        count["historical_cache_rows_without_verified_bytes"] += len(expected) - sum(
            yi in grounded_y for yi, _, _ in expected)
        count['cache_ce_eos_targets'] += sum(y[yi] == EOS for yi, _, _ in expected)
        count['cache_control_candidate_slots'] += sum(len(set(ids) & controls) for _, ids, _ in expected)
        _, cols, _, probabilities = kd_targets([{'id': rid, 'y': y}], {rid: expected}, 'cpu')
        archived = kd_targets([{'id': rid, 'y': y}], {rid: retained}, 'cpu')
        if not np.array_equal(probabilities.numpy(), archived[-1].numpy()):
            raise ValueError('retained and replayed float32 training probabilities differ')
        if cols.tolist() != [r[0] for r in expected] or not np.allclose(probabilities.sum(dim=1).numpy(), 1):
            raise ValueError('trainer refused exact cache or did not renormalize')
        inputs.append(dict(shard_offset=entry['offset'], shard_doc_sha256=sha256(blob).hexdigest(),
                           record_line_sha256=sha256(entry['record'].encode()).hexdigest(),
                           cache_line_sha256=sha256(entry['cache'].encode()).hexdigest()))
    mass = np.array(masses)
    vals = dict(top32_full_softmax_mass=mass[:, 0], projected_full_softmax_mass=mass[:, 1],
                projected_fraction_of_top32_mass=mass[:, 1] / mass[:, 0])
    return dict(counts=dict(sorted(count.items())), mass={
        key: dict(mean=float(np.mean(v)), p05=float(np.quantile(v, .05)), median=float(np.median(v)))
        for key, v in vals.items()}, exact_inputs=inputs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('sample', 'teacher', 'student'):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    raw = a.sample.read_bytes()
    entries = json.loads(raw)
    if len(entries) != 20 or len({r['id'] for r in entries}) != 20:
        raise ValueError('expected exactly 20 distinct archived docs')
    receipt = review(entries, a.teacher, a.student)
    receipt['input_sha256'] = dict(sample=sha256(raw).hexdigest(),
                                   teacher=sha256(a.teacher.read_bytes()).hexdigest(),
                                   student=sha256(a.student.read_bytes()).hexdigest())
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
