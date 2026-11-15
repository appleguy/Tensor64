#!/usr/bin/env python3
"""Build raw uint16 mix bins for the retro vs control runs (run with ~/t64-venv/bin/python on WRX80).
Trainer raw-mode source slots (labels only): fineweb=N64 retro, tinystories=other retro, instruct=P2 replay.
Docs are framed like P2: [BOS] ids [EOS] when P2 docs are (detected from the store)."""
import json, sys, sqlite3, hashlib, collections
import numpy as np
from multiprocessing import Pool
from tokenizers import Tokenizer

ADM, TOK, P2, OUT = sys.argv[1:5]
SEED = 1996
HOLD = 1000  # P2 docs held out as val
tok = Tokenizer.from_file(TOK)
BOS, EOS = 0, 1
FRAME = {}

def work(chunk):
    n64, oth = [], []
    for line in chunk:
        d = json.loads(line)
        ids = tok.encode(d["text"], add_special_tokens=False).ids
        a = np.array([BOS] + ids + [EOS] if FRAME["bos"] else ids + [EOS], dtype=np.uint16)
        (n64 if d["n64"] else oth).append(a)
    return n64, oth

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    con = sqlite3.connect(f"file:{P2}?mode=ro", uri=True)
    first = np.frombuffer(con.execute("select tokens from documents limit 1").fetchone()[0], dtype="<u2")
    last2 = [np.frombuffer(r[0], dtype="<u2")[-1] for r in con.execute("select tokens from documents limit 200")]
    FRAME["bos"] = bool(first[0] == BOS)
    FRAME["eos"] = bool(np.all(np.array(last2) == EOS))
    print("P2 framing", FRAME, flush=True)
    lines = open(ADM).read().splitlines()
    chunks = [lines[i::96] for i in range(96)]
    n64, oth = [], []
    with Pool(24) as p:
        for a, b in p.imap(work, chunks): n64 += a; oth += b
    def cat(docs):
        order = rng.permutation(len(docs))
        return np.concatenate([docs[i] for i in order])
    n64a, otha = cat(n64), cat(oth)
    docs = [np.frombuffer(r[0], dtype="<u2") for r in con.execute("select tokens from documents order by ordinal")]
    order = rng.permutation(len(docs))
    hold = [docs[i] for i in order[:HOLD]]; train = [docs[i] for i in order[HOLD:]]
    p2a, vala = np.concatenate(train).astype(np.uint16), np.concatenate(hold).astype(np.uint16)
    # retro val: last 0.5% of each retro bin is NOT held out (retro is train only); val bins reuse P2 holdout
    import os; os.makedirs(OUT, exist_ok=True)
    files = {"train_fineweb.bin": n64a, "train_tinystories.bin": otha, "train_instruct.bin": p2a,
             "val_fineweb.bin": vala, "val_tinystories.bin": vala, "val_instruct.bin": vala}
    man = {"seed": SEED, "p2_framing": {k: bool(v) for k, v in FRAME.items()}, "slots": {
        "fineweb": "N64 retro (admitted n64=True)", "tinystories": "other retro (n64=False)", "instruct": "P2 replay (minus 1000 held-out docs)"},
        "val": "1000 held-out P2 docs, all slots", "files": {}}
    for n, a in files.items():
        if n.startswith("val_") and n != "val_fineweb.bin":
            man["files"][n] = {"same_as": "val_fineweb.bin"}; os.link(f"{OUT}/val_fineweb.bin", f"{OUT}/{n}") if os.path.exists(f"{OUT}/{n}") is False else None; continue
        a.tofile(f"{OUT}/{n}"); man["files"][n] = {"tokens": int(len(a)), "sha256": sha(f"{OUT}/{n}")}
    for n in ("val_tinystories.bin", "val_instruct.bin"):
        if not os.path.exists(f"{OUT}/{n}"): __import__("shutil").copy(f"{OUT}/val_fineweb.bin", f"{OUT}/{n}")
    T = 600_000_000
    shares = {"fineweb": 0.0405, "tinystories": 0.3095, "instruct": 0.65}
    man["retro_arm_mix"] = shares; man["control_arm_mix"] = {"instruct": 1.0}
    man["epochs_retro_arm"] = {"fineweb": T * shares["fineweb"] / len(n64a), "tinystories": T * shares["tinystories"] / len(otha), "instruct": T * shares["instruct"] / len(p2a)}
    man["epochs_control_arm"] = {"instruct": T / len(p2a)}
    json.dump(man, open(f"{OUT}/mix_manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))
