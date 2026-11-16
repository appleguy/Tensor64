#!/usr/bin/env python3
"""build_mix_8k_v2.py: build mix8k-v2 for the 6.55B D640 plan with cross-source MinHash dedup drops.
usage: build_mix_8k_v2.py OUT TOK8 TOK16 P2.sqlite RETRO_ADMITTED.jsonl DROP_TSV FINEWEB_SHARE NAME=ADMITTED.jsonl ..."""
import sys, os, json, sqlite3, hashlib, collections
import numpy as np
from multiprocessing import Pool
from tokenizers import Tokenizer

OUT, TOK, TOK16, P2, RETRO, DROP_TSV, FW_SHARE_STR = sys.argv[1:8]
ACQ = dict(a.split("=", 1) for a in sys.argv[8:])
SEED, HOLD, BOS, EOS, PLAN = 1996, 1000, 0, 1, 6_553_600_000
FW_SHARE = float(FW_SHARE_STR)
INST_SHARE = 0.30
TS_SHARE = round(1.0 - FW_SHARE - INST_SHARE, 6)

tok = Tokenizer.from_file(TOK)
assert tok.get_vocab_size() == 8192 and tok.token_to_id("<|t64_bos|>") == BOS and tok.token_to_id("<|t64_eos|>") == EOS

def h(a):
    return int.from_bytes(hashlib.blake2b(a.tobytes(), digest_size=8).digest(), 'little')

P2H = None
def _init(x):
    global P2H
    P2H = x

def work(args):
    path, lo, hi, start_line, drops = args
    docs, drop_p2, drop_mh = [], 0, 0
    with open(path, "rb") as f:
        f.seek(lo)
        data = f.read(hi - lo)
    ln = start_line
    for line in data.split(b"\n"):
        if not line.strip():
            continue
        if ln in drops:
            drop_mh += 1
            ln += 1
            continue
        ln += 1
        d = json.loads(line)
        ids = np.array(tok.encode(d["text"], add_special_tokens=False).ids, dtype=np.uint16)
        if len(ids) == 0:
            continue
        if P2H is not None and (h(ids) in P2H[0] or (len(ids) >= 64 and h(ids[:64]) in P2H[1])):
            drop_p2 += 1
            continue
        docs.append(np.concatenate(([BOS], ids, [EOS])).astype(np.uint16))
    return docs, drop_p2, drop_mh

def p2work(args):
    lo, hi = args
    t16 = Tokenizer.from_file(TOK16)
    con = sqlite3.connect(f"file:{P2}?mode=ro", uri=True)
    out = []
    for (b,) in con.execute("select tokens from documents where ordinal >= ? and ordinal < ? order by ordinal", (lo, hi)):
        a = np.frombuffer(b, dtype="<u2")
        a = a[1:-1] if a[0] == BOS and a[-1] == EOS else a
        text = t16.decode(a.tolist(), skip_special_tokens=False)
        ids = tok.encode(text, add_special_tokens=False).ids
        out.append(np.array([BOS] + ids + [EOS], dtype=np.uint16))
    return out

def ranges_with_lines(path, n=256):
    size = os.path.getsize(path)
    cuts = [0]
    with open(path, "rb") as f:
        for i in range(1, n):
            f.seek(size * i // n)
            f.readline()
            cuts.append(f.tell())
    cuts.append(size)
    # Count lines per chunk to pass exact line numbers
    chunks = [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]
    res = []
    cur = 0
    with open(path, "rb") as f:
        for a, b in chunks:
            f.seek(a)
            buf = f.read(b - a)
            cnt = sum(1 for ln in buf.split(b"\n") if ln.strip())
            res.append((path, a, b, cur))
            cur += cnt
    return res

def tokenize(path, drops, procs=20):
    docs, drop_p2, drop_mh = [], 0, 0
    tasks = [(p, a, b, sl, drops) for (p, a, b, sl) in ranges_with_lines(path)]
    with Pool(procs, _init, (P2H,)) as p:
        for d, dp, dm in p.imap(work, tasks):
            docs += d
            drop_p2 += dp
            drop_mh += dm
    return docs, drop_p2, drop_mh

def sha(p):
    s = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            s.update(b)
    return s.hexdigest()

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT, exist_ok=True)
    drop_map = collections.defaultdict(set)
    if DROP_TSV and DROP_TSV != "NONE" and os.path.exists(DROP_TSV):
        with open(DROP_TSV) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                s, ln = line.split("\t")
                drop_map[s].add(int(ln))

    con = sqlite3.connect(f"file:{P2}?mode=ro", uri=True)
    lo, hi = con.execute("select min(ordinal), max(ordinal) + 1 from documents").fetchone()
    step = (hi - lo + 511) // 512
    with Pool(20) as p:
        p2docs = [d for part in p.imap(p2work, [(a, min(a + step, hi)) for a in range(lo, hi, step)]) for d in part]
    n16 = con.execute("select count(*) from documents").fetchone()[0]
    assert len(p2docs) == n16, (len(p2docs), n16)

    full, pre = set(), set()
    for a in p2docs:
        a = a[1:-1]
        full.add(h(a))
        if len(a) >= 64:
            pre.add(h(a[:64]))
    P2H = (full, pre)

    src = {}
    docs, dp, dm = tokenize(RETRO, drop_map["retro"])
    src["retro"] = (docs, dp, dm, "fineweb")
    for n, p in ACQ.items():
        docs, dp, dm = tokenize(p, drop_map[n])
        src[n] = (docs, dp, dm, "tinystories")

    stats = {}
    slots = collections.defaultdict(list)
    slot_src_toks = collections.defaultdict(dict)
    for n, (docs, dp, dm, slot) in src.items():
        toks = int(sum(len(d) for d in docs))
        stats[n] = {"docs": len(docs), "tokens": toks, "dropped_p2_dup": dp, "dropped_cross_minhash": dm, "slot": slot}
        slots[slot] += docs
        slot_src_toks[slot][n] = toks

    order = rng.permutation(len(p2docs))
    hold = [p2docs[i] for i in order[:HOLD]]
    train = [p2docs[i] for i in order[HOLD:]]
    arrs = {}
    for slot, docs in slots.items():
        o = rng.permutation(len(docs))
        arrs[slot] = np.concatenate([docs[i] for i in o])
    arrs["instruct"] = np.concatenate(train).astype(np.uint16)
    val = np.concatenate(hold).astype(np.uint16)
    stats["p2"] = {"docs": len(train), "tokens": int(len(arrs["instruct"])), "slot": "instruct", "heldout_val_docs": HOLD}

    shares = {"fineweb": FW_SHARE, "tinystories": TS_SHARE, "instruct": INST_SHARE}
    slot_toks = {slot: int(len(a)) for slot, a in arrs.items()}
    for n, st in stats.items():
        sl = st["slot"]
        sl_share = shares[sl]
        src_share = sl_share * (st["tokens"] / slot_toks[sl])
        st["share"] = src_share
        st["planned_epochs"] = (PLAN * src_share) / st["tokens"]

    man = {
        "seed": SEED,
        "plan_tokens": PLAN,
        "tokenizer": {"path": "d640/tokenizer_8k.json", "sha256": sha(TOK), "vocab_size": 8192},
        "p2_source_tokenizer_sha256": sha(TOK16),
        "sources": stats,
        "slot_tokens": slot_toks,
        "mix_shares": shares,
        "epochs_at_plan": {slot: PLAN * shares[slot] / slot_toks[slot] for slot in arrs},
        "files": {},
    }
    for slot, a in arrs.items():
        a.tofile(f"{OUT}/train_{slot}.bin")
        man["files"][f"train_{slot}.bin"] = sha(f"{OUT}/train_{slot}.bin")
    for slot in arrs:
        val.tofile(f"{OUT}/val_{slot}.bin")
    man["files"]["val_*.bin"] = {"tokens": int(len(val)), "sha256": sha(f"{OUT}/val_fineweb.bin")}
    with open(f"{OUT}/mix_manifest.json", "w") as f:
        json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))
