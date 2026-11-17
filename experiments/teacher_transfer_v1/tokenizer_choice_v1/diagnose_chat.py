#!/usr/bin/env python3
"""b-913l.2: CPU failure diagnosis of one chat checkpoint (template, greedy top-5, teacher-forced answer).

Per item (TRAIN = admitted SFT pool turns, DEV = fixed95 question + neutral reference):
  1. template: ids are [BOS USER q EOT ASSISTANT] (training format); also teacher-force the same
     answer under ablated templates (no BOS, EOS instead of EOT, no ASSISTANT marker) as a bug detector.
  2. greedy: sliding-window decode, log per step id, top-5 ids/logits, P(EOS), eviction state.
  3. teacher-forced: NLL, top-1 hit rate and gold rank per answer token, P(EOS) after the gold answer.
Output JSONL has ids, numbers and model text only (private path); no dataset text in tracker comments.
"""
import argparse, json, math, random, sys
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.g2b_sft_design import templates as t
from experiments.g2b_sft_design.g2b_window_replay_binding import sha
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

CONTEXT = 256
PROD_TOK = "21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c"


def forward(model, ids, device="cpu", context=CONTEXT):
    """Logits for the last position of ids[-context:] with the 2-token left context the runtime uses."""
    start = max(0, len(ids) - context)
    left = ([t.PAD] * max(0, 2 - start) + ids[max(0, start - 2):start])[-2:]
    x = torch.tensor([ids[start:]], dtype=torch.long, device=device)
    logits, _ = model(x, left_ctx=torch.tensor([left], dtype=torch.long, device=device))
    return logits[0].float(), start


def prompt_ids(tok, q, variant="train"):
    body = t.text_ids(tok, q)
    if variant == "train":
        return [t.BOS, t.USER, *body, t.EOT, t.ASSISTANT]
    if variant == "no_bos":
        return [t.USER, *body, t.EOT, t.ASSISTANT]
    if variant == "eos_for_eot":
        return [t.BOS, t.USER, *body, t.EOS, t.ASSISTANT]
    if variant == "no_assistant":
        return [t.BOS, t.USER, *body, t.EOT]
    raise ValueError(variant)


def teacher_force(model, tok, q, answer, variant="train"):
    p = prompt_ids(tok, q, variant)
    a = t.text_ids(tok, answer)
    ids = p + a + [t.EOS]
    if len(ids) > CONTEXT:
        return None
    with torch.inference_mode():
        start = 0
        left = [t.PAD, t.PAD]
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        logits, _ = model(x, left_ctx=torch.tensor([left], dtype=torch.long))
    logits = logits[0].float()[len(p) - 1:]
    tgt = torch.tensor(ids[len(p):])
    lp = F.log_softmax(logits, -1)
    nll = -lp[torch.arange(len(tgt)), tgt]
    rank = (logits > logits.gather(1, tgt[:, None])).sum(1)
    return {"variant": variant, "answer_tokens": len(a), "nll_answer": float(nll[:-1].sum()), "nll_per_tok": float(nll[:-1].mean()),
            "top1_hit": float((rank[:-1] == 0).float().mean()), "median_rank": int(rank[:-1].median()),
            "nll_eos": float(nll[-1]), "eos_rank": int(rank[-1]), "worst_rank": int(rank[:-1].max())}


def greedy(model, tok, q, limit=64):
    ids = prompt_ids(tok, q)
    plen = len(ids)
    gen, steps, stop = [], [], None
    evicted_prompt = 0
    for _ in range(limit):
        logits, start = forward(model, ids)
        lg = logits[-1]
        evicted_prompt = max(evicted_prompt, min(start, plen))
        top = torch.topk(lg, 5)
        probs = F.softmax(lg, -1)
        nxt = int(top.indices[0])
        steps.append({"id": nxt, "top5": [[int(i), round(float(v), 3)] for i, v in zip(top.indices, top.values)],
                      "p_top1": round(float(probs[nxt]), 4), "p_eos": round(float(probs[t.EOS]), 5), "p_eot": round(float(probs[t.EOT]), 5), "start": start})
        if nxt in (t.EOS, t.EOT):
            stop = nxt
            break
        gen.append(nxt)
        ids.append(nxt)
    return {"answer": tok.decode(gen, skip_special_tokens=True), "answer_tokens": len(gen), "stop": {None: "cap", t.EOS: "eos", t.EOT: "eot"}[stop],
            "prompt_tokens": plen, "prompt_tokens_evicted": evicted_prompt, "steps": steps,
            "ctrl_in_output": any(i < len(t.NAMES) for i in gen), "repeat_4gram": has_repeat(gen)}


def has_repeat(ids, n=4):
    seen = set()
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        if g in seen:
            return True
        seen.add(g)
    return False


def load_items(a):
    rng = random.Random(1996)
    train = [json.loads(l) for l in a.train.read_text().splitlines() if l.strip()]
    train = [r for r in train if len(r["turns"]) == 2]
    train = rng.sample(train, a.n)
    dev = [json.loads(l) for l in a.dev.read_text().splitlines() if l.strip()]
    dev = rng.sample(dev, a.n)
    items = [("TRAIN", r["candidate_id"], r["turns"][0][1], r["turns"][1][1]) for r in train]
    items += [("DEV", r["id"], r["question"], r["neutral_reference"]) for r in dev]
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=16, help="items per split")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    tok = t.load_tokenizer(a.tokenizer)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    # the production final.pt carries no replay binding; its tokenizer is the pinned p1-fit one
    if (ck.get("g2b_replay_tokenizer_sha256") or PROD_TOK) != sha(a.tokenizer):
        raise ValueError("checkpoint/tokenizer binding mismatch")
    model = T64CSHybrid(T64CSConfig(**ck["arch_config"]))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.enable_qat(bool(ck.get("qat_enabled")))
    model.eval()
    del ck
    done = set()
    if a.out.exists():
        done = {(json.loads(l)["split"], json.loads(l)["id"]) for l in a.out.read_text().splitlines() if l.strip()}
    with a.out.open("a") as f:
        for split, iid, q, ans in load_items(a):
            if (split, iid) in done:
                continue
            row = {"split": split, "id": iid, "question_tokens": len(t.text_ids(tok, q)),
                   "tf": [teacher_force(model, tok, q, ans, v) for v in ("train", "no_bos", "eos_for_eot", "no_assistant")]}
            with torch.inference_mode():
                row["greedy"] = greedy(model, tok, q)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            g = row["greedy"]
            print(split, iid, "tf_nll/tok %.2f top1 %.2f" % (row["tf"][0]["nll_per_tok"], row["tf"][0]["top1_hit"]) if row["tf"][0] else "tf skipped",
                  g["stop"], g["answer_tokens"], flush=True)


if __name__ == "__main__":
    sys.exit(main())
