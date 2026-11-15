#!/usr/bin/env python3
"""build_mix2.py (M5 Max venv): raw uint16 bins for the long retro run.
Slots (trainer raw-mode labels): fineweb=all admitted retro, tinystories=acquisition web/synthetic (cosmopedia_v2+fineweb_edu_dedup+dclm_edu,
minus P2 duplicates), instruct=P2 replay (minus 1000 held-out docs). Docs framed [BOS] ids [EOS] like P2. Seed 1996.
usage: build_mix2.py OUT TOKENIZER P2.sqlite RETRO_ADMITTED.jsonl NAME=ADMITTED.jsonl ..."""
import sys, os, json, sqlite3, hashlib, shutil, collections
import numpy as np
from multiprocessing import Pool
from tokenizers import Tokenizer

OUT, TOK, P2, RETRO = sys.argv[1:5]
ACQ = dict(a.split("=", 1) for a in sys.argv[5:])
SEED, HOLD, BOS, EOS, PLAN = 1996, 1000, 0, 1, 3_000_000_000
tok = Tokenizer.from_file(TOK)
def h(a): return int.from_bytes(hashlib.blake2b(a.tobytes(), digest_size=8).digest(), 'little')
P2H = None
def _init(x):
    global P2H
    P2H = x

def work(args):
    path, lo, hi = args
    docs, drop = [], 0
    with open(path, "rb") as f:
        f.seek(lo)
        data = f.read(hi - lo)
    for line in data.split(b"\n"):
        if not line.strip(): continue
        d = json.loads(line)
        ids = np.array(tok.encode(d["text"], add_special_tokens=False).ids, dtype=np.uint16)
        if len(ids) == 0: continue
        if P2H is not None and (h(ids) in P2H[0] or (len(ids) >= 64 and h(ids[:64]) in P2H[1])):
            drop += 1; continue
        docs.append(np.concatenate(([BOS], ids, [EOS])).astype(np.uint16))
    return docs, drop

def ranges(path, n=256):
    size = os.path.getsize(path); cuts = [0]
    with open(path, "rb") as f:
        for i in range(1, n):
            f.seek(size * i // n); f.readline(); cuts.append(f.tell())
    cuts.append(size)
    return [(path, a, b) for a, b in zip(cuts, cuts[1:]) if b > a]

def tokenize(path, procs=16):
    docs, drop = [], 0
    with Pool(procs, _init, (P2H,)) as p:
        for d, x in p.imap(work, ranges(path)): docs += d; drop += x
    return docs, drop

def sha(p):
    s = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): s.update(b)
    return s.hexdigest()

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT, exist_ok=True)
    con = sqlite3.connect(f"file:{P2}?mode=ro", uri=True)
    p2docs = [np.frombuffer(r[0], dtype="<u2") for r in con.execute("select tokens from documents order by ordinal")]
    full, pre = set(), set()
    for a in p2docs:
        a = a[1:-1] if a[0] == BOS and a[-1] == EOS else a
        full.add(h(a))
        if len(a) >= 64: pre.add(h(a[:64]))
    P2H = (full, pre)
    src = {}
    docs, drop = tokenize(RETRO); src["retro"] = (docs, drop, "fineweb")  # retro also P2-deduped
    for n, p in ACQ.items(): docs, drop = tokenize(p); src[n] = (docs, drop, "tinystories")
    stats = {}
    slots = collections.defaultdict(list)
    for n, (docs, drop, slot) in src.items():
        stats[n] = {"docs": len(docs), "tokens": int(sum(len(d) for d in docs)), "dropped_p2_dup": drop, "slot": slot}
        slots[slot] += docs
    order = rng.permutation(len(p2docs))
    hold = [p2docs[i] for i in order[:HOLD]]; train = [p2docs[i] for i in order[HOLD:]]
    arrs = {}
    for slot, docs in slots.items():
        o = rng.permutation(len(docs)); arrs[slot] = np.concatenate([docs[i] for i in o])
    arrs["instruct"] = np.concatenate(train).astype(np.uint16)
    val = np.concatenate(hold).astype(np.uint16)
    stats["p2"] = {"docs": len(train), "tokens": int(len(arrs["instruct"])), "slot": "instruct", "heldout_val_docs": HOLD}
    shares = {"fineweb": 0.17, "tinystories": 0.53, "instruct": 0.30}
    man = {"seed": SEED, "plan_tokens": PLAN, "sources": stats, "slot_tokens": {}, "mix_shares": shares, "epochs_at_plan": {}, "files": {}}
    for slot, a in arrs.items():
        a.tofile(f"{OUT}/train_{slot}.bin")
        man["slot_tokens"][slot] = int(len(a)); man["epochs_at_plan"][slot] = PLAN * shares[slot] / len(a)
        man["files"][f"train_{slot}.bin"] = sha(f"{OUT}/train_{slot}.bin")
    for slot in arrs:
        val.tofile(f"{OUT}/val_{slot}.bin")
    man["files"]["val_*.bin"] = {"tokens": int(len(val)), "sha256": sha(f"{OUT}/val_fineweb.bin")}
    json.dump(man, open(f"{OUT}/mix_manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))
