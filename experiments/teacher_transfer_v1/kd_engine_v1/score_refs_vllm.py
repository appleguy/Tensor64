#!/usr/bin/env python3
"""b-tox reference scoring through vLLM prompt_logprobs (HF-weight teachers).

Rows: {prompt, answer[, fold, id]} (dsref391.jsonl / humanref_dev860.jsonl). Teacher chat template with the user prompt,
generation prompt, then answer + the template's end-of-turn token, all answer tokens scored (T=1 logp and top-K
logprobs). Output per row: answer bytes, observed logps, top-K logprobs per token; summary adds answer BPB at T=1
and at the fit-fold temperature T* (flat-tail model as in temp_rescore.py, vocab = model vocab).
"""
import argparse, json, math, time
from pathlib import Path

GRID = [round(0.5 + 0.05 * i, 2) for i in range(41)]


def tok_logp(obs, tops, T, vocab):
    k = len(tops)
    terms = [x / T for x in tops]
    m = max(terms + [obs / T])
    s = math.fsum(math.exp(x - m) for x in terms)
    tail = max(0.0, 1.0 - math.fsum(math.exp(x) for x in tops))
    n = max(1, vocab - k)
    if tail > 1e-9:
        s += n * math.exp((math.log(tail / n)) / T - m)
    return obs / T - (m + math.log(s))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--rows", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--k", type=int, default=64)
    a.add_argument("--quant")
    a.add_argument("--gmu", type=float, default=0.9)
    a.add_argument("--max-len", type=int, default=1024)
    a.add_argument("--no-think", action="store_true")
    a = a.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tk = AutoTokenizer.from_pretrained(a.model)
    kw = {"enable_thinking": False} if a.no_think else {}
    rows = [json.loads(l) for l in open(a.rows) if l.strip()]
    reqs = []
    for r in rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        p = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        full = tk.apply_chat_template(msgs + [{"role": "assistant", "content": r["answer"]}], tokenize=False, **kw)
        pid = tk(p, add_special_tokens=False)["input_ids"]
        fid = tk(full, add_special_tokens=False)["input_ids"]
        if fid[:len(pid)] != pid:
            raise ValueError(f"template prefix mismatch row {r.get('id', r.get('index'))}")
        end = len(fid)
        # drop any trailing newline after end-of-turn so the scored span is answer + end token
        while end > len(pid) and tk.decode(fid[end - 1:end]).strip() == "":
            end -= 1
        reqs.append((fid[:end], len(pid)))
    maxl = max(len(x[0]) for x in reqs)
    if maxl + 4 > a.max_len:
        a.max_len = maxl + 8
    llm = LLM(model=a.model, max_model_len=a.max_len, gpu_memory_utilization=a.gmu, max_num_seqs=16,
              max_num_batched_tokens=4096, max_logprobs=a.k, enable_prefix_caching=False, quantization=a.quant)
    vocab = llm.llm_engine.model_config.get_vocab_size()
    t0 = time.perf_counter()
    outs = llm.generate([{"prompt_token_ids": x[0]} for x in reqs],
                        SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=a.k))
    dt = time.perf_counter() - t0
    scored, ntok = [], 0
    for r, (ids, np_), o in zip(rows, reqs, outs):
        toks = []
        for i in range(np_, len(ids)):
            lp = o.prompt_logprobs[i]
            toks.append({"obs": lp[ids[i]].logprob,
                         "top": [v.logprob for t, v in lp.items() if v.rank is not None and v.rank <= a.k]})
        ntok += len(toks)
        scored.append({"id": r.get("id", r.get("index")), "fold": r.get("fold", "report"),
                       "bytes": len(r["answer"].encode("utf8")), "toks": toks})
    nb = lambda idx: sum(scored[i]["bytes"] for i in idx)
    nll = lambda T, i: -math.fsum(tok_logp(t["obs"], t["top"], T, vocab) for t in scored[i]["toks"])
    fit = [i for i, s in enumerate(scored) if s["fold"] == "fit"] or list(range(len(scored)))
    rep = [i for i, s in enumerate(scored) if s["fold"] == "report"] or list(range(len(scored)))
    best = min(GRID, key=lambda T: math.fsum(nll(T, i) for i in fit))
    bpb = lambda T, idx: math.fsum(nll(T, i) for i in idx) / math.log(2) / nb(idx)
    summ = {"model": a.model, "rows": len(rows), "answer_tokens": ntok, "score_sec": round(dt, 1), "tok_per_s": round(sum(len(x[0]) for x in reqs) / dt, 1),
            "k": a.k, "vocab": vocab, "T_star": best, "fit_rows": len(fit), "report_rows": len(rep),
            "report_bpb_T1": bpb(1.0, rep), "report_bpb_Tstar": bpb(best, rep), "all_bpb_T1": bpb(1.0, range(len(scored)))}
    Path(a.out).write_text(json.dumps({"summary": summ, "rows": scored}))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
