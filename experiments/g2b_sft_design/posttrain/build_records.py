#!/usr/bin/env python3
"""Post-training inputs for sft_open.py from native teacher span jobs (t-train): SFT records + token-level KD cache.

Records (one file, so the pair-aware hold-out covers both): every admitted chat-supply record, plus a teacher-written
record `nemo:<id>` (default) or `lfm3:<id>` for the same prompt (sequence-level KD = CE on teacher text), pair_id = the prompt id. The tokenizer and sequence length are selectable for D640 8K.
Teacher answers: finish=eos, no <think>, markdown emphasis/headings stripped (`**`, `__`, line-leading `#`), and the
records are tokenized for the configured student sequence and may be packed across windows (templates.chat never truncates).

KD cache (sft_open --kd-cache): the teacher's own top-k logprobs per answer token (nemotron_gen_cache.py `top`) mapped to
the selected student vocabulary: a teacher token whose first byte lands where a student token starts (after markdown
stripping) gives one target for that student position; each candidate string maps to its first student token and probs sum
per student id. Positions where the teacher token ends before the student token (e.g. digit pieces) are skipped; candidates carrying markup are dropped; positions keeping < --min-mass of the listed mass are skipped.
The teacher <|im_end|> maps to the student's final EOS. Rows: {id, kd: [[y_index, [student ids], [probs]], ...]}.

usage: build_records.py --teacher items.jsonl --tokenizer STUDENT.json --teacher-tokenizer nemotron/tokenizer.json
       --out DIR [--supply chat1m_records.jsonl] [--seq-len N] [--keep K]  writes records.jsonl, kd.jsonl.gz, build.json
"""
import bisect, os, argparse, gzip, hashlib, json, math, re
from collections import Counter
from pathlib import Path

from experiments.g2b_sft_design.templates import (ASSISTANT, EOS, THINK_END, THINK_START, chat, load_tokenizer,
                                                  text_ids)
from experiments.g2b_sft_design.kd_cache_qwen import byte_decoder

SEQ = 256
DIAG = []
TEACHER_PROVENANCE = {'nemotron': ('nemo', 'nemotron_teacher'), 'lfm3': ('lfm3', 'lfm3_teacher')}
EOT_IDS = {'<|im_end|>', '</s>', '<|endoftext|>', '<|role_end|>'}  # last: Ling-3.0 end-of-turn
THINK_CLOSE = b'</think>'
MIN_THINK, MAX_THINK = 5, 40  # student tokens kept either side of THINK_START/THINK_END
MARK = re.compile(rb'\*\*|__|(?m:^[ \t]*#{1,6}[ \t]+)')


def clean_map(raw, markdown=True):
    """Strip markdown emphasis/headings and outer whitespace from bytes; returns (clean bytes, m) with m[i] = clean index
    of raw byte i (or -1 when deleted), m[len(raw)] = len(clean); kept[i] = clean bytes before raw byte i.
    markdown=False strips only outer whitespace (thinking spans keep their own punctuation)."""
    keep = bytearray(b'\1' * len(raw))
    if markdown:
        for mt in MARK.finditer(raw):
            keep[mt.start():mt.end()] = b'\0' * (mt.end() - mt.start())
    idx = [i for i in range(len(raw)) if keep[i]]
    while idx and raw[idx[0]] in b' \t\r\n':
        keep[idx.pop(0)] = 0
    while idx and raw[idx[-1]] in b' \t\r\n':
        keep[idx.pop()] = 0
    m, kept, out = [-1] * (len(raw) + 1), [0] * (len(raw) + 1), bytearray()
    for i in range(len(raw)):
        kept[i] = len(out)
        if keep[i]:
            m[i] = len(out); out.append(raw[i])
    m[len(raw)] = kept[len(raw)] = len(out)
    return bytes(out), m, kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--teacher', type=Path, required=True); ap.add_argument('--supply', type=Path)
    ap.add_argument('--tokenizer', type=Path, required=True); ap.add_argument('--teacher-tokenizer', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--teacher-family', choices=TEACHER_PROVENANCE, default='nemotron',
                    help='set lfm3 explicitly for LFM3 spans; default preserves historic Nemotron record IDs')
    ap.add_argument('--limit', type=int, default=0, help='first N teacher prompts (and only their supply pairs); 0 = all')
    ap.add_argument('--cleaned', action='store_true', help="tok-sonnet's cleaned set: its `answer` is final (cut/plain text); "
                    'truncated rows kept, KD only where our own clean decode of `ids` equals that answer')
    ap.add_argument('--seq-len', type=int, default=SEQ); ap.add_argument('--keep', type=int, default=24)
    ap.add_argument('--min-mass', type=float, default=0.5)
    ap.add_argument('--allow-truncated', action='store_true', help='keep non-EOS generations; mask their invented final EOS')
    ap.add_argument('--pack-long', action='store_true', help='allow a record to span multiple packed training windows')
    ap.add_argument('--max-think', type=int, default=MAX_THINK)
    ap.add_argument('--project', action='store_true', help='byte-prefix projection (t-train.32): student positions with no exact '
                    'teacher boundary get the teacher distribution at the containing teacher token, conditioned on the consumed '
                    'byte prefix and renormalised; exact-boundary rows are kept unchanged')
    a = ap.parse_args()
    prefix, source_family = TEACHER_PROVENANCE[a.teacher_family]
    stok = load_tokenizer(a.tokenizer)
    tj = json.loads(a.teacher_tokenizer.read_text())
    tvocab = {i: s for s, i in tj['model']['vocab'].items()}
    # every added token, not only `special`: Nemotron carries </think> as a non-special added token, and dropping it
    # would silently lose the natural-close THINK_END target (the span would end on CE-only text ids instead)
    special = {t['id']: t['content'] for t in tj['added_tokens']}
    bdec = byte_decoder()
    tbytes, first = {}, {}

    def tb(tid):  # teacher id -> bytes, 'EOT', '</think>' bytes, or None (other special / unknown)
        if tid not in tbytes:
            s = special.get(tid, tvocab.get(tid))
            if s in EOT_IDS:
                tbytes[tid] = 'EOT'
            elif s == '</think>':
                tbytes[tid] = THINK_CLOSE
            elif s is None or (s.startswith('<') and s.endswith('>')):
                tbytes[tid] = None  # control tokens and the <think> opener: never ordinary span text
            else:
                try:
                    tbytes[tid] = bytes(bdec[c] for c in s)
                except KeyError:
                    tbytes[tid] = None
        return tbytes[tid]

    def student_first(b):
        if b not in first:
            try:
                ids = text_ids(stok, b.decode('utf8'))
            except UnicodeDecodeError:
                ids = []
            first[b] = ids[0] if ids else None
        return first[b]

    def fits(turns):
        try:
            chat(stok, turns, max_tokens=None if a.pack_long else a.seq_len); return True
        except ValueError:
            return False

    def tok_bytes(ids):
        return [stok.decode([t], skip_special_tokens=False).encode('utf8') for t in ids]

    def span_rows(parts, tids, tlps, clean, m, kpre, student, base_y, end_y, think_end_y=None, boundary=False,
                  markup=True, span='answer'):
        """Teacher top-k aligned to one supervised student span -> [[y, ids, probs], ...].

        `m`/`kpre` map teacher bytes to the cleaned span; `student` are the student token byte strings and
        `base_y` is the y index of the first one. A teacher token starting where a student token starts gives that
        position one target; a teacher token strictly shorter than the student token has no valid target.
        `boundary` adds the end-of-span position (its top-k predicts EOS from the teacher's EOT row).
        `markup=False` for thinking spans, whose text keeps its own markdown (so `*`/`#` candidates are real targets)."""
        smap, total = {}, 0
        for k, sb in enumerate(student):
            smap[total] = (base_y + k, total + len(sb)); total += len(sb)
        starts, raw = [], b''
        for p in parts:
            starts.append(len(raw)); raw += p
        starts.append(len(raw))
        rows = []
        for j, b0 in enumerate(starts if boundary else starts[:-1]):
            st['kd_teacher_pos'] += 1; st[f'tp_{span}'] += 1
            if j >= len(tids):
                st[f'un_{span}_no_top'] += 1; continue
            if m[b0] < 0:
                st[f'un_{span}_stripped'] += 1; continue
            if b0 == len(raw) and boundary:  # end-of-span position: the teacher's EOT row
                if m[b0] != total:
                    st[f'un_{span}_end_mismatch'] += 1; continue
                y, cend = end_y, total
            else:
                hit = smap.get(m[b0])
                if hit is None:
                    st[f'un_{span}_mid_student_token'] += 1
                    if os.environ.get('KD_DIAG') and len(DIAG) < 4000:
                        sb = next((student[k] for k, (kk, _) in enumerate(sorted(smap.items())) if kk <= m[b0] < smap[kk][1]), b'?')
                        DIAG.append([span, (tb(tids[j][0]) if tids[j] else None), raw[max(0, b0 - 12):b0 + 12], sb])
                    continue
                y, cend = hit
            if b0 < len(raw) and kpre[starts[j + 1]] < cend:  # teacher token is a strict prefix of the student token:
                st['kd_short_teacher'] += 1; st[f'un_{span}_short_teacher'] += 1; continue         # its candidates are sub-token pieces, not student-token targets
            agg, tot, kept = {}, 0.0, 0.0
            for c, lp in zip(tids[j], tlps[j]):
                p = math.exp(lp); tot += p
                cbytes = tb(c)
                if cbytes == 'EOT':
                    sid = EOS if y == end_y else None
                elif cbytes == THINK_CLOSE:
                    sid = THINK_END if y == think_end_y else None
                elif isinstance(cbytes, bytes) and (not markup or not (
                        MARK.search(cbytes) or b'*' in cbytes or b'#' in cbytes)):
                    sid = student_first(cbytes)
                else:
                    sid = None
                if sid is not None:
                    agg[sid] = agg.get(sid, 0.0) + p; kept += p
            if not agg or kept < a.min_mass * tot:
                st['kd_low_mass'] += 1; st[f'un_{span}_low_mass'] += 1; continue
            top = sorted(agg.items(), key=lambda kv: -kv[1])[:a.keep]
            rows.append([y, [k for k, _ in top], [round(v, 5) for _, v in top]])
        if a.project:
            rows.extend(project_rows(parts, tids, tlps, m, starts, raw, student, base_y, {r[0] for r in rows}, markup, span))
        return rows

    def project_rows(parts, tids, tlps, m, starts, raw, student, base_y, covered, markup, span):
        """Byte-prefix projection for student positions the exact-boundary path left without a target. The student token
        starting at clean byte sb sits inside (or at the start of a longer-than-teacher token) teacher token j; the
        candidates there that agree with the consumed prefix raw[starts[j]:r] and extend past it, cut at the prefix, give the
        next-bytes distribution; each remainder maps to its first student token, probs renormalised over the compatible mass."""
        inv = {}
        for i, c in enumerate(m[:len(raw)]):
            if c >= 0:
                inv.setdefault(c, i)
        out, sb = [], 0
        for k, tokb in enumerate(student):
            y, sstart = base_y + k, sb
            sb += len(tokb)
            if y in covered:
                continue
            st['kd_proj_try'] += 1
            r = inv.get(sstart)
            if r is None:
                st[f'un_{span}_proj_nostart'] += 1; continue
            j = bisect.bisect_right(starts, r) - 1
            if j >= len(tids):
                st[f'un_{span}_proj_no_top'] += 1; continue
            pre = raw[starts[j]:r]
            agg, tot, kept = {}, 0.0, 0.0
            for c, lp in zip(tids[j], tlps[j]):
                cb = tb(c)
                if not isinstance(cb, bytes) or len(cb) <= len(pre) or not cb.startswith(pre):
                    continue
                p = math.exp(lp); tot += p
                if markup and (MARK.search(cb) or b'*' in cb or b'#' in cb):
                    continue
                sid = student_first(cb[len(pre):])
                if sid is not None:
                    agg[sid] = agg.get(sid, 0.0) + p; kept += p
            if not agg or kept < a.min_mass * tot:
                st['kd_proj_low_mass'] += 1; continue
            top = sorted(agg.items(), key=lambda kv: -kv[1])[:a.keep]
            out.append([y, [i for i, _ in top], [round(v / tot, 5) for _, v in top]])
            st['kd_proj_pos'] += 1; st['kd_proj_mid' if pre else 'kd_proj_short'] += 1
        return out

    def close_row(tids, tlps, y, markup=False):
        """KD at THINK_END: only when the teacher closed the span naturally (a `</think>` candidate)."""
        agg, tot, kept = {}, 0.0, 0.0
        for c, lp in zip(tids, tlps):
            p = math.exp(lp); tot += p
            cb = tb(c)
            if cb == THINK_CLOSE:
                sid = THINK_END
            elif isinstance(cb, bytes) and (not markup or not (
                    MARK.search(cb) or b'*' in cb or b'#' in cb)):
                sid = student_first(cb)
            else:
                sid = None
            if sid is not None:
                agg[sid] = agg.get(sid, 0.0) + p; kept += p
        if not agg or kept < a.min_mass * tot:
            st['kd_low_mass'] += 1; return None
        top = sorted(agg.items(), key=lambda kv: -kv[1])[:a.keep]
        return [y, [k for k, _ in top], [round(v, 5) for _, v in top]]

    st = Counter()
    supply = {}
    if a.supply:
        for l in a.supply.open(encoding='utf8'):
            if l.strip():
                r = json.loads(l)
                if r.get('accepted_for_training') is not False:
                    supply[r['record_id']] = r
    a.out.mkdir(parents=True, exist_ok=True)
    seen, prompts = set(), []
    think_lengths = []
    rec_out = (a.out / 'records.jsonl').open('w', encoding='utf8')
    kd_out = gzip.open(a.out / 'kd.jsonl.gz', 'wt', encoding='utf8')
    with a.teacher.open(encoding='utf8') as f:
        for l in f:
            if a.limit and len(prompts) >= a.limit:
                break
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                st['t_partial_line'] += 1; continue  # live file: the last line may be mid-write
            if r['id'] in seen:
                continue
            seen.add(r['id']); st['t_read'] += 1
            ids, (tid, tlp) = r['ids'], r['top']
            eos = r.get('finish') == 'eos' and ids and tb(ids[-1]) == 'EOT'
            if not eos and not (a.cleaned or a.allow_truncated):
                st['t_drop_not_eos'] += 1; continue
            parts = [tb(t) for t in (ids[:-1] if eos else ids)]
            if any(not isinstance(p, bytes) for p in parts) or b'<think' in b''.join(parts):
                st['t_drop_special'] += 1; continue
            raw = b''.join(parts)
            clean, m, kpre = clean_map(raw)
            try:
                text = clean.decode('utf8')
            except UnicodeDecodeError:
                st['t_drop_utf8'] += 1; continue
            kd_ok = eos or a.allow_truncated
            if a.cleaned:
                kd_ok = kd_ok and r['answer'].strip() == text
                text = r['answer'].strip()
                st['t_cleaned_kd_text_match'] += kd_ok
            if not text or '<think' in text or '</think>' in text:
                st['t_drop_empty'] += 1; continue
            st['t_markdown_stripped'] += len(clean) != len(raw.strip())
            th = r.get('think')
            think_text, think_ids, think_parts, think_top = None, [], None, None
            if th:
                think_top = th.get('top', [[], []])
                think_parts = [tb(t) for t in th.get('ids', [])]
                if any(not isinstance(p, bytes) for p in think_parts) or b'<think' in b''.join(think_parts) \
                        or THINK_CLOSE in b''.join(think_parts):
                    st['t_drop_think_special'] += 1; continue
                traw = b''.join(think_parts)
                tclean, tm, tkpre = clean_map(traw, markdown=False)
                try:
                    think_text = tclean.decode('utf8')
                except UnicodeDecodeError:
                    st['t_drop_think_empty'] += 1; continue
                if not think_text:
                    st['t_drop_think_empty'] += 1; continue
            sup = supply.get(r['id'])
            turns = [['user', r['prompt']], ['assistant', {'think': think_text, 'text': text} if think_text else text]]
            if sup is not None and sup['turns'][-1][0] == 'assistant' and len(sup['turns']) == 2:
                turns[0] = list(sup['turns'][0])  # identical prompt text as the supply record
            try:
                all_ids, all_y = chat(stok, turns, max_tokens=None if a.pack_long else a.seq_len)
            except ValueError:
                st['t_drop_window'] += 1; continue
            a_idx = max(i for i, v in enumerate(all_ids) if v == ASSISTANT)
            kd = []
            if think_text:
                t_end = all_ids.index(THINK_END, a_idx + 2)
                think_ids = all_ids[a_idx + 2:t_end]
                if not MIN_THINK <= len(think_ids) <= a.max_think:
                    st['t_drop_think_short' if len(think_ids) < MIN_THINK else 't_drop_think_long'] += 1; continue
                think_lengths.append(len(think_ids))
                ans_student = tok_bytes(all_ids[t_end + 1:])
                if kd_ok:
                    think_end_y = t_end - 1
                    teacher_think = list(zip(think_top[0], think_top[1]))
                    kd.extend(span_rows(think_parts, [c for c, _ in teacher_think], [p for _, p in teacher_think],
                                        tclean, tm, tkpre, tok_bytes(think_ids), a_idx + 1, None, think_end_y,
                                        markup=False, span='think'))
                    if th.get('natural') and th.get('close'):
                        row = close_row(th['close']['top'][0], th['close']['top'][1], think_end_y, markup=False)
                        if row:
                            kd.append(row); st['kd_close_pos'] += 1
                    kd.extend(span_rows(parts, tid, tlp, clean, m, kpre, ans_student, t_end, len(all_ids) - 1,
                                        boundary=eos))
                answer_y = t_end
            else:
                answer_y = a_idx
                if kd_ok:
                    kd.extend(span_rows(parts, tid, tlp, clean, m, kpre, tok_bytes(all_ids[a_idx + 1:]),
                                        answer_y, len(all_ids) - 1, boundary=eos))
            prompts.append(r['id'])
            rid = prefix + ':' + r['id']
            rec_out.write(json.dumps({'record_id': rid, 'pair_id': r['id'], 'source_family': source_family,
                                      'accepted_for_training': True, 'completion_finished': bool(eos), 'turns': turns}, ensure_ascii=False) + '\n')
            st['t_kept'] += 1
            st['t_think_kept'] += bool(think_text)
            kd.sort(key=lambda row: row[0])
            st['kd_sup_pos'] += sum(1 for v in all_y if v >= 0) if all_y and isinstance(all_y[0], int) else 0
            st['kd_pos'] += len(kd)
            st['kd_think_pos'] += sum(1 for row in kd if think_text and row[0] < answer_y)
            if kd:
                kd_out.write(json.dumps({'id': rid, 'kd': kd}) + '\n')
    for pid in (prompts if a.limit else supply):
        s = supply.get(pid)
        if s is None:
            continue
        if fits(s['turns']):
            q = dict(s); q.setdefault('pair_id', s['record_id']); rec_out.write(json.dumps(q, ensure_ascii=False) + '\n'); st['s_kept'] += 1
        else:
            st['s_drop_window'] += 1
    rec_out.close(); kd_out.close()
    if DIAG:
        (a.out / 'diag_mid.json').write_text(json.dumps([[d[0], repr(d[1]), repr(d[2]), repr(d[3])] for d in DIAG]))
    st['kd_aligned_frac'] = round(st['kd_pos'] / max(1, st['kd_teacher_pos']), 4)
    info = {'teacher': str(a.teacher), 'supply': str(a.supply) if a.supply else None, 'limit': a.limit,
            'seq_len': a.seq_len, 'kd_keep': a.keep, 'student_vocab_size': stok.get_vocab_size(),
            'teacher_family': a.teacher_family, 'teacher_record_prefix': prefix,
            'teacher_tokenizer_sha256': hashlib.sha256(a.teacher_tokenizer.read_bytes()).hexdigest(),
            'student_tokenizer_sha256': hashlib.sha256(a.tokenizer.read_bytes()).hexdigest(),
            'think_span_lengths': sorted(think_lengths), **st}
    (a.out / 'build.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps(info))


if __name__ == '__main__':
    main()
