#!/usr/bin/env python3
"""LFM3 d1 top-32 shards -> D640 student aligned-position KD cache (t-train.10.6 KD-on arm).

Records are the same assistant-only records as the KD-off CE control (`build_kd_ce_records.py`: one empty user turn,
teacher doc text as the assistant turn). For each record the teacher ids/top-32/logprobs come from the matching
kd_lfm3_d1 .bin shard (doc id = record_id). Teacher and student token byte spans are exact: teacher bytes via the
tokenizer's byte-level vocab, student bytes via the D640 8K tokenizer's byte-level vocab; supervised student positions
are the assistant content + final EOS from `templates.chat`. A KD row is emitted only where a teacher token starts at a
byte where a supervised student token also starts (strict 1:1); each teacher candidate projects to the student token with
identical bytes (exact 1-token projection, summed when candidates collide). Rows: {id, kd: [[y_index, [student ids],
[probs]], ...]} -> sft_open.py --kd-cache.

usage: build_kd_on_lfm3.py RECORDS OUT.jsonl.gz SHARD.bin [SHARD.bin ...] --teacher-tokenizer T --tokenizer S
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kd_bin  # noqa: E402


def byte_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def vocab_bytes(tok_json, name):
    """id -> bytes for every ordinary vocab entry (byte-level BPE), validated by a round trip."""
    tj = json.loads(Path(tok_json).read_text())
    bdec = byte_decoder()
    vb = {}
    for s, i in tj['model']['vocab'].items():
        try:
            vb[i] = bytes(bdec[c] for c in s)
        except KeyError:
            continue
    return vb


def check_roundtrip(tok, vb, name):
    text = 'The quick brown fox jumps -- naïve café 42.'
    ids = tok.encode(text, add_special_tokens=False).ids
    got = b''.join(vb.get(i, b'') for i in ids)
    assert got == text.encode('utf8'), f'{name} byte-level vocab round trip failed: {got[:40]!r}'
    return True


def supervised_starts(x, y, svb):
    """[(byte_start, y_index, nbytes)] for the first consecutive run of supervised targets (an EOS target has 0 bytes).

    y[i] is the next-token target at position i (x[i + 1]); the KD y index is that position i, matching sft_open's
    kd_cache rows (kd_cache_qwen.student_spans: y index = ids index - 1)."""
    starts, pos, prev = [], 0, None
    for i in range(len(y) - 1):
        if y[i] == -100:
            continue
        b = svb.get(x[i + 1])
        if b is None:
            continue  # special target (EOS/BOS): no bytes, cannot anchor a 1:1 row
        if prev is not None and i != prev + 1:
            break  # non-contiguous supervised run: only one assistant span per record
        starts.append((pos, i, len(b)))
        pos += len(b)
        prev = i
    return starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('records', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('shards', nargs='+', type=Path)
    ap.add_argument('--teacher-tokenizer', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--max-docs', type=int, default=0)
    a = ap.parse_args()

    from tokenizers import Tokenizer
    from experiments.g2b_sft_design.sft_open import load_documents
    from experiments.g2b_sft_design.templates import load_tokenizer, IGNORE

    ttok = Tokenizer.from_file(str(a.teacher_tokenizer))
    tok = load_tokenizer(a.tokenizer)
    tvb = vocab_bytes(a.teacher_tokenizer, 'teacher')
    svb = vocab_bytes(a.tokenizer, 'student')
    check_roundtrip(ttok, tvb, 'teacher')
    check_roundtrip(tok, svb, 'student')
    srev = {b: i for i, b in svb.items()}

    docs = {d['id']: d for d in load_documents(a.records, tok, a.seq_len)}
    print(json.dumps({'records': len(docs)}), flush=True)
    stats = {'docs': 0, 'teacher_pos': 0, 'aligned_pos': 0, 'rows': 0, 'cand': 0, 'proj': 0}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    with gzip.open(a.out, 'wt', encoding='utf8') as f:
        for shard in a.shards:
            bins = kd_bin.read_bin(shard)
            for rid, (ids, tids, tlps) in bins.items():
                if rid in done or rid not in docs:
                    continue
                done.add(rid)
                doc = docs[rid]
                nbytes = [len(tvb.get(t, b'')) for t in ids]
                span = supervised_starts(doc['x'], doc['y'], svb)
                if not span:
                    continue
                smap = {b: (y, nb) for b, y, nb in span}
                stats['docs'] += 1
                rows, tstart = [], 0
                for j, tid in enumerate(ids):
                    nb = nbytes[j]
                    if nb and tstart in smap:
                        y_idx = smap[tstart][0]
                        if doc['y'][y_idx] == IGNORE:
                            tstart += nb
                            continue
                        pr = {}
                        for c, lp in zip(tids[j], tlps[j]):
                            p = math.exp(float(lp))  # lp are teacher logprobs (f16)
                            b = tvb.get(int(c))
                            sid = srev.get(b) if b is not None else None
                            if sid is None:
                                continue
                            pr[sid] = pr.get(sid, 0.0) + p
                        stats['teacher_pos'] += 1
                        if pr:
                            stats['aligned_pos'] += 1
                            stats['rows'] += 1
                            stats['cand'] += int(len(tids[j]))
                            stats['proj'] += len(pr)
                            rows.append([y_idx, [int(s) for s in pr], [float(p) for p in pr.values()]])
                    tstart += nb
                if rows:
                    f.write(json.dumps({'id': rid, 'kd': rows}) + '\n')
                if a.max_docs and stats['docs'] >= a.max_docs:
                    print(json.dumps(stats), flush=True)
                    return
    stats['kd_aligned_frac'] = round(stats['aligned_pos'] / max(1, stats['teacher_pos']), 4)
    stats['proj_frac'] = round(stats['proj'] / max(1, stats['cand']), 4)
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
