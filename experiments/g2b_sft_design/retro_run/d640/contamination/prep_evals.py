"""prep_evals.py OUT: tokenize eval sets with the D640 8k tokenizer, write OUT/grams.bin (unique 13-gram hashes, uint64 LE)
and OUT/items.json (per item: set, id, ntok, gram indices). Hash: Horner h=h*P+(tok+1) mod 2^64, same as scan.go."""
import glob, json, os, sys
import numpy as np
from tokenizers import Tokenizer

N, P, M = 13, 1000003, (1 << 64) - 1
V = "/Volumes/Vault/Tensor64"
TOK = f"{V}/b-913l8-refresh/tokenizer_8k.json"
EV = f"{V}/b-913l8-refresh/evals"
P2 = "/Volumes/Vault/Agentic/Tensor64/working/corpus_admission_p2_v1"
FIELDS = ("question", "prompt", "answer", "neutral_reference", "ultra_reference", "source_passage")
tok = Tokenizer.from_file(TOK)

def grams(ids):
    out = []
    for i in range(len(ids) - N + 1):
        h = 0
        for t in ids[i:i + N]: h = (h * P + t + 1) & M
        out.append(h)
    return out

def sets():
    for f in sorted(glob.glob(f"{EV}/*.jsonl")):
        name = os.path.basename(f)[:-6]
        for j, line in enumerate(open(f)):
            if not line.strip(): continue
            m = json.loads(line)
            iid = str(m.get("id") or m.get("prompt_id") or f"line{j}")
            yield name, iid, [m[k] for k in FIELDS if m.get(k)]
    raw = open(f"{P2}/DEV.utf8.bin", "rb").read()
    for line in open(f"{P2}/DEV.jsonl"):
        r = json.loads(line); s = r["original_utf8"]
        yield "p2_dev240", r["doc_id"], [raw[s["offset"]:s["offset"] + s["length"]].decode("utf-8")]
    for f in sorted(glob.glob(f"{V}/t-train38*/**/*.jsonl", recursive=True)):  # t-train.38 benchmark subsets, if present
        name = "bench_" + os.path.basename(f)[:-6]
        for j, line in enumerate(open(f)):
            if line.strip():
                m = json.loads(line)
                yield name, str(m.get("id", j)), [v for v in m.values() if isinstance(v, str) and len(v) > 20]

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
uniq, items = {}, []
for name, iid, texts in sets():
    idx, nt = set(), 0
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False).ids; nt += len(ids)
        for h in grams(ids): idx.add(uniq.setdefault(h, len(uniq)))
    items.append({"set": name, "id": iid, "ntok": nt, "grams": sorted(idx)})
np.array(list(uniq), dtype="<u8").tofile(f"{out}/grams.bin")
json.dump(items, open(f"{out}/items.json", "w"))
print(len(items), "items", len(uniq), "unique 13-grams")
