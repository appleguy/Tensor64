#!/usr/bin/env python3
"""Build a sparse Qwen -> P16 first-token KD cache for a chat-SFT record set (b-tox pick: Qwen teacher, P16 student).

For each record the Qwen chat template (thinking off) renders the same turns; Qwen scores every assistant-content token
with top-K prompt_logprobs (vLLM). A Qwen token that starts at a byte where a P16 assistant token also starts gives one
KD target for that student position: each top-K Qwen token's string is mapped to its FIRST P16 token and the
probabilities are summed per P16 id (a first-token marginal; the Qwen end-of-turn maps to the student's final EOS).
Positions where the byte starts differ get no KD term (plain CE). Output rows: {id, pos, ids, probs, mass} where pos is
the y index (next-token target position) in templates.chat(), ids/probs are the P16 targets (probs sum to `mass` <= 1).
"""
import argparse, gzip, json, math, time
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from experiments.g2b_sft_design.templates import load_tokenizer, text_ids, chat, EOS, EOT, BOS, SYSTEM, USER, ASSISTANT, IGNORE


def byte_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def student_spans(tok, turns):
    """Per assistant turn: (content, [(byte_start_in_content, y_index)...], eos_y_index_or_None)."""
    out, pos = [], 1  # ids[0] = BOS
    conv = turns[1:] if turns[0][0] == 'system' else turns
    for index, (role, text) in enumerate(turns):
        pos += 1  # role marker
        body = text_ids(tok, text)
        if role == 'assistant':
            starts, b = [], 0
            for k, t in enumerate(body):
                starts.append((b, pos + k - 1))  # y index = ids index - 1
                b += len(tok.decode([t], skip_special_tokens=False).encode('utf8'))
            end_y = pos + len(body) - 1  # y index of the EOS/EOT target
            out.append((text, starts, end_y, index == len(turns) - 1))
        pos += len(body) + 1  # body + EOS/EOT
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--teacher', required=True)
    a.add_argument('--tokenizer', required=True)
    a.add_argument('--records', nargs='+', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--k', type=int, default=32)
    a.add_argument('--keep', type=int, default=24)
    a.add_argument('--quant')
    a.add_argument('--gmu', type=float, default=0.95)
    a.add_argument('--limit', type=int, default=0)
    a.add_argument('--shard', default='0/1', help='i/n: take records with index %% n == i')
    a = a.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    stok = load_tokenizer(Path(a.tokenizer))
    qtk = AutoTokenizer.from_pretrained(a.teacher)
    bdec = byte_decoder()
    tokstr = {}

    def cand(tid):  # Qwen token id -> str or None (partial UTF-8) ; end-of-turn -> 'EOT'
        if tid not in tokstr:
            s = qtk.convert_ids_to_tokens(tid)
            if s in ('<|im_end|>', '<|endoftext|>'):
                tokstr[tid] = 'EOT'
            else:
                try:
                    tokstr[tid] = bytes(bdec[c] for c in s).decode('utf8')
                except (KeyError, UnicodeDecodeError):
                    tokstr[tid] = None
        return tokstr[tid]
    first = {}

    def p16_first(s):
        if s not in first:
            ids = text_ids(stok, s)
            first[s] = ids[0] if ids else None
        return first[s]

    recs = []
    for path in a.records:
        for l in open(path, encoding='utf8'):
            if l.strip():
                r = json.loads(l)
                if r.get('accepted_for_training') is False:
                    continue
                recs.append(r)
    if a.limit:
        recs = recs[:a.limit]
    si, sn = map(int, a.shard.split('/'))
    recs = recs[si::sn]
    reqs, plans = [], []
    for r in recs:
        turns = [(role, text) for role, text in r['turns']]
        msgs = [{'role': role, 'content': text} for role, text in turns]
        rendered = qtk.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        enc = qtk(rendered, add_special_tokens=False, return_offsets_mapping=True)
        spans, cursor = [], 0
        for (content, starts, end_y, final) in student_spans(stok, turns):
            c0 = rendered.find(content, cursor)
            if c0 < 0:
                spans = None; break
            spans.append((content, starts, end_y, final, c0, c0 + len(content)))
            cursor = c0 + len(content)
        if not spans or len(enc['input_ids']) > 1500:
            continue
        reqs.append(enc['input_ids']); plans.append((r['record_id'], enc['offset_mapping'], spans, rendered))
    print('records', len(recs), 'planned', len(reqs), flush=True)
    llm = LLM(model=a.teacher, max_model_len=1600, gpu_memory_utilization=a.gmu, max_num_seqs=16, max_num_batched_tokens=8192,
              max_logprobs=a.k, enable_prefix_caching=False, quantization=a.quant)
    t0 = time.perf_counter()
    outs = llm.generate([{'prompt_token_ids': x} for x in reqs], SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=a.k))
    sec = time.perf_counter() - t0
    n_pos = n_hit = 0
    mass_sum = 0.0
    with gzip.open(a.out, 'wt', encoding='utf8') as f:
        for ids, (rid, offs, spans, rendered), o in zip(reqs, plans, outs):
            rows = []
            for content, starts, end_y, final, c0, c1 in spans:
                sstart = {b: y for b, y in starts}
                for i, (cs, ce) in enumerate(offs):
                    is_end = final and cs == c1 and qtk.convert_ids_to_tokens(ids[i]) == '<|im_end|>'
                    if not (c0 <= cs < c1) and not is_end:
                        continue
                    n_pos += 1
                    if is_end:
                        y = end_y
                    else:
                        b = len(content[:cs - c0].encode('utf8'))
                        y = sstart.get(b)
                        if y is None or ce > c1:
                            continue
                    lp = o.prompt_logprobs[i]
                    agg = defaultdict(float)
                    for tid, v in lp.items():
                        if v.rank is None or v.rank > a.k:
                            continue
                        s = cand(tid)
                        if s is None:
                            continue
                        if s == 'EOT':
                            agg[EOS] += math.exp(v.logprob)  # nonfinal EOT is masked in y; trainer applies the y mask
                        else:
                            t = p16_first(s)
                            if t is not None:
                                agg[t] += math.exp(v.logprob)
                    if not agg:
                        continue
                    top = sorted(agg.items(), key=lambda kv: -kv[1])[:a.keep]
                    m = sum(p for _, p in top)
                    n_hit += 1; mass_sum += m
                    rows.append([y, [t for t, _ in top], [round(p, 5) for _, p in top]])
            f.write(json.dumps({'id': rid, 'kd': rows}) + '\n')
    print(json.dumps({'records': len(reqs), 'assistant_positions': n_pos, 'aligned': n_hit, 'aligned_frac': n_hit / max(n_pos, 1),
                      'mean_kept_mass': mass_sum / max(n_hit, 1), 'sec': round(sec, 1)}))


if __name__ == '__main__':
    main()
