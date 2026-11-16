#!/usr/bin/env python3
"""t-train.20: smaller student tokenizers (4K/6K) vs 8K-16K and the KD soft-target coverage per teacher. CPU only, no training.

4K/6K are fitted exactly like the frozen 8K mix (chat1m_tokenizer_table.fit at 4f1e9095: fit_v3 + chat1m TRAIN answers, P1 envelope,
BPE min_frequency 2) - it is a fresh fit, not a merge-prefix subset; the 8K refit must reproduce sha 27ac228a or the script aborts.
Texts: panel391 (b-tox-dsref, sha 5593b9d1) and a 5,000-answer sha-ordered sample of the chat1m answers (pilot_records.jsonl), ASCII-normalised.
KD rule (build_records.span_rows): student token [s,e) gets a soft target iff a teacher token starts at s and ends >= e; a teacher token that
starts at s but ends < e is skipped ("short"); no teacher start at s = inside a longer teacher token (hard target only).
Not modelled: the later candidate filter (markup / unmappable candidates). Run: small_vocab_v1.py OUT.json (python with `tokenizers`).
"""
import hashlib, json, sys, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenizers import Tokenizer  # noqa: E402
from build_closure_fit import FIT_V3_PATH  # noqa: E402
import e2a_align as E  # noqa: E402
from chat1m_tokenizer_table_fit import fit  # noqa: E402

W = Path('/Volumes/NVM/Tensor64-Private/working')
RECORDS = W / 'chat-supply-20261114/pilot_records.jsonl'
PANEL = W / 'b-tox-dsref/panel391.jsonl'
PANEL_SHA = '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1'
FROZEN8K = W / 'd640-8k-frozen/tokenizer.json'
MIX_TMP = Path('/Volumes/NVM/AI_Agent_Runtime/tmp/t913l2/tokt')
V4 = W / 'tokenizer_choice_v4'
TT = W / 'teacher_tokenizers_20261110'
TEACHERS = {'Nemotron': W / 'teacher_instruction_transfer_20261101/nemotron-post/tokenizer.json',
            'Qwen3.6': TT / 'Qwen3.6-35B-A3B.tokenizer.json', 'Ling': TT / 'Ling-3.0-tiny.tokenizer.json',
            'Mellum': TT / 'Mellum2-12B-A2.5B-Instruct.tokenizer.json'}
UNSUPPORTED = {'Gemma4': 'SentencePiece-style, not ByteLevel', 'Xing4.0': 'tokenizer.model (not ByteLevel)'}
PER_TEACHER = {'Nemotron': 'Nemotron3.5', 'Qwen3.6': 'Qwen3.6', 'Ling': 'Ling3.0', 'Mellum': 'Mellum2'}
ROW_D640, HEAD_A_D640, HEAD_A_D512 = 340, 41280, 33024   # i4 row + ten scales; head A is 128xD i4 + one q15 scale per 8x64 tile
MS = {8192: 190.6, 16384: 235.0}                          # measured N64 ms/token; other sizes linear between/through these
EXPERT_B = 2 * (512 * 640 // 2 + (512 // 8) * (640 // 64) * 2) + (640 * 512 // 2 + (640 // 8) * (512 // 64) * 2)  # D640 expert (wg/wu 512x640, wd 640x512; one q15 scale per 8x64 tile)


def norm(t):
    return unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode('ascii')


def heldout(rid):
    return int(hashlib.sha256(rid.encode()).hexdigest(), 16) % 100 < 15


def byte_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


DEC = byte_decoder()


def spans(tok, texts):
    """Per text: list of (start_byte, end_byte) of each token, or None when the tokenizer is not byte-exact on that text."""
    special = {t.content for t in tok.get_added_tokens_decoder().values() if t.special}
    out = []
    for text, enc in zip(texts, tok.encode_batch(texts, add_special_tokens=False)):
        pos, sp = 0, []
        for t in enc.tokens:
            n = len(t.encode()) if t in special else len(bytes(DEC[c] for c in t))
            sp.append((pos, pos + n)); pos += n
        out.append(sp if pos == len(text.encode()) else None)
    return out


def coverage(student, teacher):
    soft = short = inside = pos = tb = tb_hit = used = 0
    for s_sp, t_sp in zip(student, teacher):
        if s_sp is None or t_sp is None:
            continue
        used += 1
        tend = dict(t_sp)                       # teacher start -> end
        sstart = {a for a, _ in s_sp}
        tb += len(t_sp); tb_hit += sum(1 for a, _ in t_sp if a in sstart)
        for a, b in s_sp:
            pos += 1
            e = tend.get(a)
            if e is None: inside += 1
            elif e >= b: soft += 1
            else: short += 1
    return dict(docs=used, student_positions=pos, soft=soft / pos, short_teacher=short / pos, inside_teacher_token=inside / pos,
                teacher_boundaries_in_student=tb_hit / tb)


def main(out):
    recs = [json.loads(l) for l in open(RECORDS) if l.strip()]
    tr, ho, allans = [], [], []
    for r in recs:
        for t in r['turns']:
            if t[0] == 'assistant':
                a = norm(t[1]); allans.append((hashlib.sha256((r['record_id'] + a).encode()).hexdigest(), a))
                (ho if heldout(r['record_id']) else tr).append(a)
    sample = [a for _, a in sorted(allans)[:5000]]
    raw = PANEL.read_bytes(); assert hashlib.sha256(raw).hexdigest() == PANEL_SHA
    panel = [norm(json.loads(l)['answer']) for l in raw.decode().splitlines() if l.strip()]
    assert len(panel) == 391
    p1 = json.loads(E.P1_PATH.read_text())
    base = [norm(json.loads(l)['text']) for l in FIT_V3_PATH.open(encoding='utf-8')]
    d = Path(sys.argv[2]) if len(sys.argv) > 2 else MIX_TMP.parent / 'small_vocab_v1'
    d.mkdir(parents=True, exist_ok=True)
    stud = {}
    for V, label in ((4096, '4K'), (6144, '6K'), (8192, '8K'), (12288, '12K'), (16384, '16K')):
        p = d / f'mix-{V}.json'
        if V >= 12288: p = MIX_TMP / f'mix-{V}.json'            # reuse the t-train.8 fits
        elif not p.exists(): p.write_text(json.dumps(fit(base + tr, V, p1), ensure_ascii=False))
        stud[label] = (V, p, 'mix')
    sha8 = hashlib.sha256(stud['8K'][1].read_bytes()).hexdigest()
    assert sha8 == hashlib.sha256(FROZEN8K.read_bytes()).hexdigest(), 'fresh 8K fit != frozen 8K: recipe mismatch'
    for t, n in PER_TEACHER.items():
        for V, label in ((4096, 'T4'), (8192, 'T8')):
            stud[f'{t}-{label}'] = (V, V4 / f'{n}-{V}/tokenizer.json', 'teacher-closure')
    ttok = {t: Tokenizer.from_file(str(p)) for t, p in TEACHERS.items()}
    texts = {'panel391': panel, 'chat1m5k': sample}
    tsp = {(t, k): spans(tk, v) for t, tk in ttok.items() for k, v in texts.items()}
    rows = []
    for label, (V, p, kind) in stud.items():
        tk = Tokenizer.from_file(str(p)); assert tk.get_vocab_size() == V, (label, tk.get_vocab_size())
        row = dict(student=label, vocab=V, kind=kind, sha8=hashlib.sha256(p.read_bytes()).hexdigest()[:8], text={}, kd={})
        for k, v in texts.items():
            sp = spans(tk, v); n = sum(len(s) for s in sp); nb = sum(len(x.encode()) for x in v)
            row['text'][k] = dict(answers=len(v), tok_per_answer=n / len(v), bytes_per_token=nb / n)
        hn = sum(len(tk.encode(a).ids) for a in ho) / len(ho); row['tok_per_answer_heldout3687'] = hn
        for t in TEACHERS:
            row['kd'][t] = {k: coverage(spans(tk, v), tsp[(t, k)]) for k, v in texts.items()}
        ms = MS[8192] + (V - 8192) * (MS[16384] - MS[8192]) / 8192
        row['n64'] = dict(ms_per_token=ms, sec_per_answer_chat1m=ms * row['text']['chat1m5k']['tok_per_answer'] / 1000,
                          embed_bytes_d640=V * ROW_D640, head_b_bytes=V * 64 + V // 2, head_a_bytes_d640=HEAD_A_D640,
                          logits_q6_bytes=8 * V, rdram_head_total=HEAD_A_D640 + V * 64 + V // 2 + 8 * V)
        rows.append(row)
        print(label, V, round(row['text']['chat1m5k']['tok_per_answer'], 1), {t: round(row['kd'][t]['chat1m5k']['soft'], 3) for t in TEACHERS}, flush=True)
    base8 = next(r for r in rows if r['student'] == '8K')['n64']
    for r in rows:
        fb = base8['rdram_head_total'] - r['n64']['rdram_head_total']; fe = base8['embed_bytes_d640'] - r['n64']['embed_bytes_d640']
        r['n64'].update(freed_rdram_vs_8k=fb, freed_embed_vs_8k=fe, freed_embed_in_experts=fe / EXPERT_B,
                        freed_rdram_in_experts=fb / EXPERT_B)
    Path(out).write_text(json.dumps(dict(unsupported_teachers=UNSUPPORTED, expert_bytes_d640_est=EXPERT_B, ms_model='linear through measured 8K 190.6 / 16K 235.0',
                                         train_answers=len(tr), heldout_answers=len(ho), rows=rows), indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
