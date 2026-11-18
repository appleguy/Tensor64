#!/usr/bin/env python3
"""Share of LFM3 top-32 probability mass that projects exactly onto student tokens (b-856u0).

Per teacher position (teacher token starting at byte b0 of the generated text):
  aligned    b0 is the start of a student token in the student tokenization of the whole text
  exact      aligned position, candidate bytes encode (standalone) to exactly one student token
  multi      aligned position, candidate spans >= 2 student tokens (only its first token is a valid target)
  unmapped   aligned position, candidate is a control token or not valid UTF-8 text
  misaligned b0 is inside a student token: the position has no student target at all
Headline `exact_share` = mean over all positions of exact mass / top-32 mass (misaligned positions count 0).

usage: exact_projection.py --teacher-tokenizer T.json --student-tokenizer S.json SRC.jsonl [SRC.jsonl ...] [--out R.json]
SRC rows: items.jsonl (think/answer `ids`+`top` = [ids, logprobs] per position) or historical flat replay with --legacy-flat-shift (known misalignment for llama_prefill_topk).
Use flat_projection_audit.py for source-bound llama_prefill_topk JSONL analysis.
"""
import argparse, json, math, sys
from pathlib import Path

from tokenizers import Tokenizer

from experiments.g2b_sft_design.kd_cache_qwen import byte_decoder

MAX_POS_PER_DOC = None


def teacher_bytes(tj):
    vocab = {i: s for s, i in tj['model']['vocab'].items()}
    special = {t['id']: t['content'] for t in tj['added_tokens']}
    bdec = byte_decoder()
    cache = {}

    def tb(tid):
        if tid not in cache:
            s = special.get(tid, vocab.get(tid))
            if s is None or (s.startswith('<') and s.endswith('>')) or s.startswith('<|'):
                cache[tid] = None
            else:
                try:
                    cache[tid] = bytes(bdec[c] for c in s)
                except KeyError:
                    cache[tid] = None
        return cache[tid]
    return tb


def spans(rec):
    """Yield (ids, [(cand ids, logprobs)] per position) for each scored span of a source row."""
    if 'top_ids' in rec:
        yield rec['ids'], list(zip(rec['top_ids'], rec['top_lp']))
        return
    for key in ('think', 'answer'):
        sp = rec.get(key) if isinstance(rec.get(key), dict) else None
        if sp and sp.get('top'):
            yield sp['ids'], list(zip(*sp['top']))
    if isinstance(rec.get('top'), list) and rec.get('ids'):
        yield rec['ids'], list(zip(*rec['top']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', nargs='+', type=Path)
    ap.add_argument('--teacher-tokenizer', type=Path, required=True)
    ap.add_argument('--student-tokenizer', type=Path, required=True, nargs='+')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--max-tokens', type=int, default=0)
    ap.add_argument('--legacy-flat-shift', action='store_true',
                    help='reproduce the historical incorrect +1 shift on flat next-ID JSONL')
    a = ap.parse_args()
    tb = teacher_bytes(json.loads(a.teacher_tokenizer.read_text()))
    studs = {p: Tokenizer.from_file(str(p)) for p in a.student_tokenizer}
    res = {str(p): dict(pos=0, aligned=0, exact=0.0, multi=0.0, unmapped=0.0, aligned_mass=0.0, exact_aligned=0.0, tokens=0)
           for p in studs}
    single = {p: {} for p in studs}
    seen = 0
    for src in a.src:
        for line in src.open(encoding='utf8'):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # truncated tail row of a live scorer file
                continue
            if 'top_ids' in rec and not a.legacy_flat_shift:
                ap.error('flat rows require source-bound flat_projection_audit, '
                         'or explicit --legacy-flat-shift for historical replay')
            for ids, tops in spans(rec):
                parts = [tb(t) for t in ids]
                if any(p is None for p in parts):
                    continue
                raw = b''.join(parts)
                try:
                    text = raw.decode('utf8')
                except UnicodeDecodeError:
                    continue
                starts_b, o = [], 0
                for p in parts:
                    starts_b.append(o); o += len(p)
                n = min(len(tops), len(ids))
                shift = 0
                if 'top_ids' in rec:  # historical replay only; actual scorer stored next IDs
                    shift = 1
                for sp_, stok in studs.items():
                    enc = stok.encode(text, add_special_tokens=False)
                    cb = {}
                    acc = 0
                    for ch_i, ch in enumerate(text):
                        cb[ch_i] = acc; acc += len(ch.encode('utf8'))
                    sstarts = {cb[s] for s, _ in enc.offsets if s in cb}
                    r = res[str(sp_)]
                    for j in range(n):
                        pi = j + shift
                        if pi >= len(ids):
                            continue
                        b0 = starts_b[pi]
                        cids, lps = tops[j]
                        tot = exact = multi = unm = 0.0
                        al = b0 in sstarts
                        for c, lp in zip(cids, lps):
                            p = math.exp(lp); tot += p
                            if not al:
                                continue
                            by = tb(c)
                            if by is None:
                                unm += p; continue
                            try:
                                s = by.decode('utf8')
                            except UnicodeDecodeError:
                                unm += p; continue
                            k = single[sp_].get(by)
                            if k is None:
                                k = single[sp_][by] = len(stok.encode(s, add_special_tokens=False).ids) if s else 0
                            if k == 1:
                                exact += p
                            elif k > 1:
                                multi += p
                            else:
                                unm += p
                        if tot <= 0:
                            continue
                        r['pos'] += 1; r['tokens'] += 1
                        if al:
                            r['aligned'] += 1
                            r['aligned_mass'] += 1
                            r['exact'] += exact / tot; r['multi'] += multi / tot; r['unmapped'] += unm / tot
                seen += n
            if a.max_tokens and seen >= a.max_tokens:
                break
    out = {}
    for p, r in res.items():
        n, al = r['pos'], r['aligned']
        out[p] = {'positions': n, 'aligned_frac': round(al / n, 4) if n else None,
                  'exact_share': round(r['exact'] / n, 4) if n else None,
                  'exact_share_aligned': round(r['exact'] / al, 4) if al else None,
                  'multi_share_aligned': round(r['multi'] / al, 4) if al else None,
                  'unmapped_share_aligned': round(r['unmapped'] / al, 4) if al else None}
        print(Path(p).parent.name, out[p])
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
