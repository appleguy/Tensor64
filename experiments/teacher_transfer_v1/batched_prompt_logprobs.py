#!/usr/bin/env python3
"""b-rd6e batched teacher scorer: one vLLM prefill per sequence returns top-K prompt logprobs at every position.

Replaces the serial e2b_mellum_score.py path (one llama-server request per position, 481 tok/s). Token-id
prompts only (skip_tokenizer_init), so the teacher tokenizer is applied by the caller. Output per position:
top-K ids/logprobs (normalized over the full vocab, so logZ is implicit) and the target token's logprob.
--bench N uses N synthetic id sequences for a throughput measurement; --ids FILE reads {"ids":[...]} JSONL.
"""
import argparse, json, random, time


def extract_rows(seq, prompt_logprobs, k):
    """Per position: None (no logprobs, position 0) or {tgt: target logprob, top: [[id, logprob]] ranked, rank <= k}."""
    rows = []
    for tok, lp in zip(seq, prompt_logprobs):
        if lp is None:
            rows.append(None)
            continue
        top = sorted(lp.items(), key=lambda kv: kv[1].rank)
        rows.append({"tgt": lp[tok].logprob if tok in lp else None,
                     "top": [[i, round(v.logprob, 5)] for i, v in top if v.rank is not None and v.rank <= k]})
    return rows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--k", type=int, default=32)
    a.add_argument("--bench", type=int, default=0)
    a.add_argument("--seq-len", type=int, default=256)
    a.add_argument("--ids")
    a.add_argument("--out")
    a.add_argument("--gmu", type=float, default=0.55)
    a.add_argument("--max-seqs", type=int, default=32)
    a.add_argument("--batched-tokens", type=int, default=16384)
    a.add_argument("--eager", action="store_true")
    a.add_argument("--quant", help="vLLM online quantization, e.g. fp8")
    a.add_argument("--skip-tokenizer", action="store_true", help="token-id prompts only; fails for multimodal processors")
    a = a.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, skip_tokenizer_init=a.skip_tokenizer, max_model_len=a.seq_len + 8, gpu_memory_utilization=a.gmu,
              max_num_seqs=a.max_seqs, max_num_batched_tokens=a.batched_tokens, max_logprobs=a.k,
              enable_prefix_caching=False, enforce_eager=a.eager, quantization=a.quant)
    if a.ids:
        seqs = [json.loads(l)["ids"] for l in open(a.ids)]
    else:
        r = random.Random(1996)
        seqs = [[r.randrange(1000, 20000) for _ in range(a.seq_len)] for _ in range(a.bench)]
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=a.k)
    prompts = [{"prompt_token_ids": s} for s in seqs]
    llm.generate(prompts[:2], sp)  # warmup
    t = time.perf_counter()
    outs = llm.generate(prompts, sp)
    dt = time.perf_counter() - t
    n = sum(len(s) for s in seqs)
    print(json.dumps({"seqs": len(seqs), "tokens": n, "sec": round(dt, 2), "tok_per_s": round(n / dt, 1), "k": a.k}))
    if a.out:
        with open(a.out, "w") as f:
            for s, o in zip(seqs, outs):
                rows = extract_rows(s, o.prompt_logprobs, a.k)
                f.write(json.dumps({"ids": s, "rows": rows}) + "\n")


if __name__ == "__main__":
    main()
