#!/usr/bin/env python3
"""Tokenize a prepped JSONL with the frozen 8K tokenizer into a document pool.
Writes OUT_PREFIX.bin (uint16, every doc = [BOS] ids [EOS]) and OUT_PREFIX.lens.npy (uint32 tokens per doc incl. BOS/EOS).
usage: tokenize_pool.py TOKENIZER.json IN.jsonl OUT_PREFIX [--threads N] [--max-rows N] [--skip N --take N (line shard)]
Env RAYON_NUM_THREADS is set from --threads before tokenizers is imported."""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("tok"); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--max-rows", type=int, default=-1)
ap.add_argument("--batch", type=int, default=4096)
a = ap.parse_args()
os.environ["RAYON_NUM_THREADS"] = str(a.threads)
os.environ["TOKENIZERS_PARALLELISM"] = "true"
import numpy as np
from tokenizers import Tokenizer

tok = Tokenizer.from_file(a.tok)
BOS, EOS = 0, 1
assert tok.get_vocab_size() == 8192 and tok.token_to_id("<|t64_bos|>") == BOS and tok.token_to_id("<|t64_eos|>") == EOS
fout = open(a.out + ".bin", "wb")
lens = []
t_read = t_enc = t_write = 0.0
nbytes = 0
batch = []


def flush():
    global t_enc, t_write
    t0 = time.perf_counter()
    encs = tok.encode_batch(batch, add_special_tokens=False)
    t1 = time.perf_counter()
    arrs = []
    for e in encs:
        ids = e.ids
        arrs.append(np.array([BOS] + ids + [EOS], dtype=np.uint16))
        lens.append(len(ids) + 2)
    fout.write(np.concatenate(arrs).tobytes())
    t2 = time.perf_counter()
    t_enc += t1 - t0
    t_write += t2 - t1
    batch.clear()


t_start = time.perf_counter()
rows = 0
with open(a.inp, "rb", buffering=8 << 20) as f:
    while True:
        t0 = time.perf_counter()
        line = f.readline()
        if not line:
            break
        batch.append(json.loads(line)["text"])
        nbytes += len(line)
        t_read += time.perf_counter() - t0
        rows += 1
        if len(batch) >= a.batch:
            flush()
        if a.max_rows >= 0 and rows >= a.max_rows:
            break
if batch:
    flush()
fout.close()
np.save(a.out + ".lens.npy", np.array(lens, dtype=np.uint32))
wall = time.perf_counter() - t_start
ntok = int(np.sum(lens, dtype=np.uint64))
print(json.dumps({"in": a.inp, "rows": rows, "tokens": ntok, "mb_in": round(nbytes / 1e6, 1), "wall_s": round(wall, 2),
                  "read_decode_s": round(t_read, 2), "encode_s": round(t_enc, 2), "write_s": round(t_write, 2),
                  "rows_per_s": round(rows / wall), "mb_per_s": round(nbytes / 1e6 / wall, 1),
                  "tok_per_s": round(ntok / wall), "threads": a.threads}))
