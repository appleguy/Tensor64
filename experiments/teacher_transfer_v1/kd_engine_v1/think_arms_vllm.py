#!/usr/bin/env python3
"""b-tox LFM2.5 think arms through one vLLM engine (replaces the llama-server gen/build/split chain of lfm_think_arms.py).

Per panel row: greedy-generate the model's own think block for the unique prompt (cut at </think>), then score
think tokens and reference-answer tokens (+ end-of-turn) after it at T=1.
Arm (a) answer after own thinking = answer BPB over reference bytes; arm (b) think+answer = think_nll + answer_nll.
Rows whose think never closes within --max-tokens are reported, not scored.
"""
import argparse, json, math, time
from pathlib import Path


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--panel", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--max-tokens", type=int, default=2048)
    a.add_argument("--gmu", type=float, default=0.9)
    a = a.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tk = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.panel) if l.strip()]
    prompts = sorted({r["prompt"] for r in rows})
    tmpl = {p: tk.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts}
    pid = {p: tk(tmpl[p], add_special_tokens=False)["input_ids"] for p in prompts}
    llm = LLM(model=a.model, max_model_len=a.max_tokens + 1536, gpu_memory_utilization=a.gmu, max_num_seqs=32,
              max_num_batched_tokens=8192, max_logprobs=1, enable_prefix_caching=False)
    t0 = time.perf_counter()
    gens = llm.generate([{"prompt_token_ids": pid[p]} for p in prompts], SamplingParams(max_tokens=a.max_tokens, temperature=0.0))
    gsec = time.perf_counter() - t0
    think = {}
    for p, g in zip(prompts, gens):
        raw = g.outputs[0].text
        think[p] = None
        if "</think>" in raw:
            blk = raw[:raw.index("</think>") + 8]
            think[p] = blk if "<think>" in blk else "<think>" + blk
    eot = tk.eos_token_id
    reqs, meta, skipped = [], [], 0
    for r in rows:
        t = think[r["prompt"]]
        if t is None:
            skipped += 1
            continue
        ti = tk(t, add_special_tokens=False)["input_ids"]
        ai = tk(r["answer"], add_special_tokens=False)["input_ids"] + [eot]
        ids = pid[r["prompt"]] + ti + ai
        reqs.append(ids)
        meta.append((len(pid[r["prompt"]]), len(ti), len(ai), len(r["answer"].encode("utf8"))))
    t1 = time.perf_counter()
    outs = llm.generate([{"prompt_token_ids": x} for x in reqs], SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1))
    ssec = time.perf_counter() - t1
    tn = an = 0.0
    ab = tt = at = 0
    per = []
    for ids, (np_, nt, na, nb), o in zip(reqs, meta, outs):
        lp = [o.prompt_logprobs[i][ids[i]].logprob for i in range(np_, len(ids))]
        t_nll = -math.fsum(lp[:nt]); a_nll = -math.fsum(lp[nt:])
        tn += t_nll; an += a_nll; ab += nb; tt += nt; at += na
        per.append({"think_tokens": nt, "answer_tokens": na, "think_nll": t_nll, "answer_nll": a_nll, "answer_bpb": a_nll / math.log(2) / nb})
    ks = sorted(p["think_tokens"] for p in per)
    summ = {"rows": len(per), "skipped_unclosed": skipped, "unique_prompts": len(prompts), "unclosed_prompts": sum(v is None for v in think.values()),
            "answer_bytes": ab, "answer_tokens": at, "arm_a_answer_after_think_bpb": an / math.log(2) / ab,
            "arm_b_think_plus_answer_nll_nats": tn + an, "arm_b_bits_per_answer_byte": (tn + an) / math.log(2) / ab,
            "think_nll_nats": tn, "answer_nll_nats": an, "think_tokens_median_p90_max": [ks[len(ks) // 2], ks[int(.9 * len(ks))], ks[-1]],
            "gen_sec": round(gsec, 1), "score_sec": round(ssec, 1)}
    Path(a.out).write_text(json.dumps({"summary": summ, "per_row": per, "think": think}, ensure_ascii=False))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
