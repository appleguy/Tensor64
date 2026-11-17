#!/usr/bin/env python3
"""t-train.8 CPU half: student-tokenizer table for the chat1m SFT set (8K/12K/16K/24K).

Candidates per size V: generic (fit_v3 BPE, existing V3 dirs), mix (fit_v3 + chat1m TRAIN answers, P1 envelope, fitted here),
and the Qwen3.6 teacher-closure subset BPE (V4 dirs, 8K/16K only; 12K/24K not built). Held-out = 15% of record_ids by hash.
Metrics on held-out answers: tokens/answer, tokens/word, share of single-byte tokens (byte-fallback proxy); on scorecard
prompts: tokens per prompt. N64 pricing: n64_cost_rows (D512) plus a D640 variant (row 320 B i4 + ten scales = 340 B; head A
128x640 i4 + 256 B scales = 41,216 B; head B bytes do not depend on D). Seconds per answer at 1.0 tok/s = tokens/answer.
Run (t64-tokenize venv for fits; the placer needs t64-rdram-placer): chat1m_tokenizer_table.py RECORDS OUT_DIR
Output has numbers only (no dataset text).
"""
import hashlib, json, statistics, sys, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenizers import AddedToken, Tokenizer, models, trainers  # noqa: E402
from build_closure_fit import CONTROLS, FIT_V3_PATH, byte_alphabet  # noqa: E402
import e2a_align as E  # noqa: E402

ROOT = HERE.parents[2]
V3 = Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v3')
V4 = Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v4')
SCORE = [ROOT / 'experiments/teacher_transfer_v1/scorecard_v1/multiturn_panel10.jsonl']
SIZES = (8192, 12288, 16384, 24576)
D640_ROW, D640_A = 340, 41216


def norm(t):
    return unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode('ascii')


def heldout(rid):
    return int(hashlib.sha256(rid.encode()).hexdigest(), 16) % 100 < 15


def fit(texts, size, p1):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = Tokenizer.from_str(json.dumps(p1)).pre_tokenizer
    tr = trainers.BpeTrainer(vocab_size=size, min_frequency=2, show_progress=False,
                             special_tokens=[AddedToken(c, special=True, normalized=False) for c in CONTROLS],
                             initial_alphabet=sorted(byte_alphabet().values()))
    tok.train_from_iterator(texts, tr)
    m = json.loads(tok.to_str())['model']
    return dict(p1, model=dict(p1['model'], vocab=m['vocab'], merges=[list(x) if not isinstance(x, str) else x.split(' ', 1) for x in m['merges']]))


def metrics(path, answers, prompts):
    tok = Tokenizer.from_file(str(path))
    vocab = tok.get_vocab()
    single = {i for t, i in vocab.items() if len(t) == 1}
    n_ans = [tok.encode(a).ids for a in answers]
    toks = sum(map(len, n_ans))
    words = sum(len(a.split()) for a in answers)
    sb = sum(1 for ids in n_ans for i in ids if i in single)
    pl = [len(tok.encode(p).ids) for p in prompts]
    return dict(tok_per_answer=toks / len(answers), tok_per_word=toks / words, single_byte_share=sb / toks,
                prompt_tok_mean=statistics.mean(pl))


def main(records, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in open(records) if l.strip()]
    tr_ans, ho_ans = [], []
    for r in recs:
        a = [norm(t[1]) for t in r['turns'] if t[0] == 'assistant']
        (ho_ans if heldout(r['record_id']) else tr_ans).extend(a)
    prompts = []
    for l in open(ROOT / 'experiments/g2b_evaluation_v1/gate_panel.jsonl'):
        prompts.append(norm(json.loads(l)['question']))
    for p in SCORE:
        for l in open(p):
            prompts += [norm(u) for u in json.loads(l)['user_turns']]
    p1 = json.loads(E.P1_PATH.read_text())
    base = [norm(json.loads(l)['text']) for l in FIT_V3_PATH.open(encoding='utf-8')]
    sys.path.insert(0, str(HERE))
    import n64_cost_rows as C
    rows = []
    for V in SIZES:
        cands = [('generic', V3 / f'bpe-{V}/tokenizer.json')]
        mp = out / f'mix-{V}.json'
        if not mp.exists():
            mp.write_text(json.dumps(fit(base + tr_ans, V, p1), ensure_ascii=False))
        cands.append(('mix', mp))
        qp = V4 / f'Qwen3.6-{V}/tokenizer.json'
        if qp.exists():
            cands.append(('qwen-closure', qp))
        for kind, p in cands:
            m = metrics(p, ho_ans, prompts)
            c = C.cost_from_inventory(f'{kind}-{V}', *C.tables(p))
            v = c['vocab']
            d640_rows = v * D640_ROW
            d640_req = c['rdram_requested_b'] - C.A_BYTES + D640_A  # core_rest at D640 unknown: delta only
            rows.append(dict(kind=kind, vocab=v, **m, sec_per_answer_at_1tps=m['tok_per_answer'],
                             words_per_s_at_1tps=1 / m['tok_per_word'],
                             embed_d512_b=c['embed_rows_b'], embed_d640_b=d640_rows, head_b_b=c['head_b_b'],
                             tok_tables_b=c['merges_b'] + c['offsets_b'] + c['pool_b'] + 512,
                             rdram_free_d512_b=c['rdram_free_b'], strict_d512=c['strict_layout_status'],
                             rdram_requested_d640_delta_b=d640_req - c['rdram_requested_b'],
                             sc64_assets_d512_b=c['sc64_task_assets_b'],
                             sc64_assets_d640_b=c['sc64_task_assets_b'] - c['embed_rows_b'] + d640_rows - C.A_BYTES + D640_A + 0))
    (out / 'table.json').write_text(json.dumps(dict(heldout_answers=len(ho_ans), train_answers=len(tr_ans), prompts=len(prompts), rows=rows), indent=1))
    print('kind vocab tok/ans tok/word sb% prompt embD512 embD640 headB tables free512 strict')
    for r in rows:
        print(f"{r['kind']:13s} {r['vocab']:6d} {r['tok_per_answer']:6.1f} {r['tok_per_word']:.3f} {100*r['single_byte_share']:5.1f} {r['prompt_tok_mean']:5.1f} "
              f"{r['embed_d512_b']:9d} {r['embed_d640_b']:9d} {r['head_b_b']:8d} {r['tok_tables_b']:8d} {r['rdram_free_d512_b']:8d} {r['strict_d512']}")


if __name__ == '__main__':
    main(*sys.argv[1:3])
