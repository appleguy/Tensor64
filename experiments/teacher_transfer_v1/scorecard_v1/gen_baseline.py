#!/usr/bin/env python3
"""b-913l.1: baseline generations for one checkpoint with the shipped sampler (g2a: repetition factor 1.3).

Sampler: logits of every token seen anywhere in the prompt/response so far (never evicted) are divided by 1.3
if positive, multiplied by 1.3 if negative; then greedy argmax, lowest id on ties. Trainer CPU forward is the
stand-in for the console: b-ecz proved 2,048/2,048 parity.
Single-turn panel rows: {id, question, reference}; multi-turn rows: {id, user_turns}. Output JSONL per item.
"""
import argparse, json, sys
from pathlib import Path
import torch
from experiments.g2b_sft_design import templates as t
from experiments.g2b_sft_design.g2b_window_replay_binding import sha
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

CONTEXT, FACTOR, PROD_TOK = 256, 1.3, "21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c"


def next_token(model, ids, seen):
    start = max(0, len(ids) - CONTEXT)
    left = ([t.PAD] * max(0, 2 - start) + ids[max(0, start - 2):start])[-2:]
    logits, _ = model(torch.tensor([ids[start:]]), left_ctx=torch.tensor([left]))
    lg = logits[0, -1].float()
    idx = torch.tensor(sorted(seen))
    v = lg[idx]
    lg[idx] = torch.where(v > 0, v / FACTOR, v * FACTOR)
    return int(lg.argmax()), start


def reply(model, tok, ids, seen, limit):
    gen, stop, evicted = [], None, 0
    plen = len(ids)
    for _ in range(limit):
        nxt, start = next_token(model, ids, seen)
        evicted = max(evicted, min(start, plen))
        if nxt in (t.EOS, t.EOT):
            stop = nxt
            break
        gen.append(nxt); ids.append(nxt); seen.add(nxt)
    return gen, {None: "cap", t.EOS: "eos", t.EOT: "eot"}[stop], evicted


def user_turn(tok, ids, seen, q):
    body = t.text_ids(tok, q)
    ids += ([t.BOS] if not ids else []) + [t.USER, *body, t.EOT, t.ASSISTANT]
    seen.update(ids)


def main():
    p = argparse.ArgumentParser()
    for n in ("checkpoint", "tokenizer", "single", "multi", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--tokenizer-sha", default=PROD_TOK, help="expected tokenizer sha256 (screen arms with a non-p1 tokenizer pass theirs)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    tok = t.load_tokenizer(a.tokenizer)
    assert sha(a.tokenizer) == a.tokenizer_sha
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = T64CSHybrid(T64CSConfig(**ck["arch_config"]))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.enable_qat(bool(ck.get("qat_enabled"))); model.eval(); del ck
    done = {json.loads(l)["id"] for l in a.out.read_text().splitlines() if l.strip()} if a.out.exists() else set()
    rows = [("single", json.loads(l)) for l in a.single.read_text().splitlines() if l.strip()]
    rows += [("multi", json.loads(l)) for l in a.multi.read_text().splitlines() if l.strip()]
    with a.out.open("a") as f, torch.inference_mode():
        for kind, r in rows:
            if r["id"] in done:
                continue
            ids, seen, turns = [], set(), []
            qs = [r["question"]] if kind == "single" else r["user_turns"]
            for q in qs:
                user_turn(tok, ids, seen, q)
                gen, stop, ev = reply(model, tok, ids, seen, a.limit)
                if stop == "eot" or stop == "cap":
                    ids.append(t.EOT)
                turns.append({"user": q, "answer": tok.decode(gen, skip_special_tokens=True), "stop": stop, "tokens": len(gen), "evicted": ev})
            f.write(json.dumps({"id": r["id"], "kind": kind, "turns": turns, **({"reference": r.get("reference")} if kind == "single" else {})}, ensure_ascii=False) + "\n")
            f.flush()
            print(r["id"], [x["stop"] for x in turns], flush=True)


if __name__ == "__main__":
    sys.exit(main())
