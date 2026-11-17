#!/usr/bin/env python3
"""b-913l.4.1: matched pretrain token shards for the capacity screen (CPU, run on WRX80 with the t64-venv python).

One seeded document draw from the P2 general store (all dclm_edu0, ids under the 16K p1 tokenizer 21e89114) feeds both arms:
  16k: the stored ids, unchanged (BOS content EOS per document).
  8k: the same documents decoded with the 16K tokenizer and re-encoded with the chat1m-fit mix-8K tokenizer (same BOS/EOS ids).
Train = documents until >= TRAIN_TOKENS 16K tokens; val = the next documents until >= VAL_TOKENS (held-out; per-tokenizer val bytes
are recorded so heldout cost compares as bits per byte). Output dirs are token-only exports the trainer reads (train_N.bin, val.bin,
export_manifest.json). usage: build_shards.py STORE.sqlite TOK16.json TOK8.json OUT_DIR [TRAIN_TOKENS] [VAL_TOKENS]
"""
import json, sqlite3, sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

BOS, EOS = 0, 1
SEED = 4100


def main(store, tok16, tok8, out, train_tokens=54_000_000, val_tokens=1_000_000):
    out = Path(out)
    t16, t8 = Tokenizer.from_file(tok16), Tokenizer.from_file(tok8)
    c = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    ords = [r[0] for r in c.execute("select ordinal from documents")]
    np.random.default_rng(SEED).shuffle(ords)
    res = {}
    for name in ("16k", "8k"):
        (out / name).mkdir(parents=True, exist_ok=True)
        res[name] = {"train": [], "val": [], "val_bytes": 0, "train_bytes": 0}
    n16 = {"train": 0, "val": 0}
    split, docs = "train", {"train": [], "val": []}
    for o in ords:
        (blob,) = c.execute("select tokens from documents where ordinal=?", (o,)).fetchone()
        a = np.frombuffer(blob, dtype=np.uint16)
        if split == "train" and n16["train"] >= train_tokens:
            split = "val"
        if split == "val" and n16["val"] >= val_tokens:
            break
        ids = a.tolist()
        text = t16.decode([i for i in ids if i not in (BOS, EOS)], skip_special_tokens=False)
        ids8 = [BOS] + t8.encode(text).ids + [EOS]
        res["16k"][split].append(a)
        res["8k"][split].append(np.asarray(ids8, dtype=np.uint16))
        res["16k"][split + "_bytes"] += len(text.encode())
        res["8k"][split + "_bytes"] += len(text.encode())
        n16[split] += len(a)
        docs[split].append(int(o))
    for name, vocab in (("16k", 16384), ("8k", 8192)):
        d = out / name
        tr = np.concatenate(res[name]["train"]); va = np.concatenate(res[name]["val"])
        assert tr.max() < vocab and va.max() < vocab
        tr.tofile(d / "train_0.bin"); va.tofile(d / "val.bin")
        (d / "export_manifest.json").write_text(json.dumps({
            "tokenizer": {"dtype": "uint16", "vocab_size": vocab}, "seed": SEED, "train_docs": len(docs["train"]), "val_docs": len(docs["val"]),
            "train_tokens": int(len(tr)), "val_tokens": int(len(va)), "train_bytes": res[name]["train_bytes"], "val_bytes": res[name]["val_bytes"],
            "source": "p2 general.sqlite (tokenizer 21e89114), seeded shuffle, decoded text identical across arms"}, indent=1))
        print(name, len(tr), len(va), res[name]["val_bytes"])
    (out / "docs.json").write_text(json.dumps(docs))


if __name__ == "__main__":
    main(*sys.argv[1:5], *map(int, sys.argv[5:7]))
