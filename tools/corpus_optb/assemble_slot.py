#!/usr/bin/env python3
"""Assemble one trainer slot (train_<slot>.bin / val_<slot>.bin / stats_<slot>.json) from tokenized pools.
usage: assemble_slot.py OUTDIR SLOT SPEC.json
SPEC.json: {"seed": 1996, "components": [{"name": "...", "pool": "/path/prefix" (prefix.bin + prefix.lens.npy),
            "min_len": 0, "max_len": 2048, "cap_tokens": 0 (0 = no cap), "label": "free text"}, ...]}
Documents are chosen per component (length window, then a seeded random sample until cap_tokens unique tokens),
all chosen documents are shuffled together, every 1000th document (index % 1000 == 999) goes to val.
Every document is [BOS] text [EOS] as written by tokenize_pool.py. Byte size check: file bytes == 2 * tokens."""
import json, os, sys, time
import numpy as np

out_dir, slot, spec_path = sys.argv[1], sys.argv[2], sys.argv[3]
spec = json.load(open(spec_path))
rng = np.random.default_rng(spec.get("seed", 1996))
t0 = time.time()
pools, comp_info, picks = [], [], []
for ci, c in enumerate(spec["components"]):
    lens = np.load(c["pool"] + ".lens.npy").astype(np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    mm = np.memmap(c["pool"] + ".bin", dtype=np.uint16, mode="r")
    assert mm.shape[0] == offs[-1], (c["pool"], mm.shape[0], offs[-1])
    ok = np.nonzero((lens >= c.get("min_len", 0)) & (lens <= c.get("max_len", 1 << 30)))[0]
    avail_docs, avail_tok = len(ok), int(lens[ok].sum())
    cap = int(c.get("cap_tokens", 0))
    if cap and avail_tok > cap:
        ok = rng.permutation(ok)
        cs = np.cumsum(lens[ok])
        ok = ok[: int(np.searchsorted(cs, cap)) + 1]
    pools.append((mm, offs, lens))
    picks.append(np.stack([np.full(len(ok), ci, dtype=np.int64), ok.astype(np.int64)], axis=1))
    comp_info.append({"name": c["name"], "label": c.get("label", ""), "pool": c["pool"], "pool_docs": int(len(lens)), "pool_tokens": int(lens.sum()),
                      "window": [c.get("min_len", 0), c.get("max_len", None)], "cap_tokens": cap,
                      "window_docs_available": avail_docs, "window_tokens_available": avail_tok,
                      "chosen_docs": int(len(ok)), "chosen_tokens": int(lens[ok].sum())})
allp = np.concatenate(picks)
allp = allp[rng.permutation(len(allp))]
os.makedirs(out_dir, exist_ok=True)
ftr = open(f"{out_dir}/train_{slot}.bin", "wb", buffering=16 << 20)
fva = open(f"{out_dir}/val_{slot}.bin", "wb", buffering=4 << 20)
tr_tok = va_tok = tr_docs = va_docs = 0
tr_lens, va_lens = [], []
comp_tr = {c["name"]: [0, 0] for c in spec["components"]}
for i, (ci, di) in enumerate(allp):
    mm, offs, lens = pools[ci]
    a = mm[offs[di]: offs[di + 1]]
    if i % 1000 == 999:
        fva.write(a.tobytes()); va_tok += len(a); va_docs += 1; va_lens.append(len(a))
    else:
        ftr.write(a.tobytes()); tr_tok += len(a); tr_docs += 1; tr_lens.append(len(a))
        n = spec["components"][ci]["name"]; comp_tr[n][0] += 1; comp_tr[n][1] += len(a)
ftr.close(); fva.close()
L = np.array(tr_lens, dtype=np.int64)
fit = {str(n): {"docs_pct": round(100.0 * float((L <= n).mean()), 2), "tokens_pct": round(100.0 * float(L[L <= n].sum() / L.sum()), 2)} for n in (128, 512, 2048)}
sz_tr = os.path.getsize(f"{out_dir}/train_{slot}.bin"); sz_va = os.path.getsize(f"{out_dir}/val_{slot}.bin")
assert sz_tr == 2 * tr_tok and sz_va == 2 * va_tok, (sz_tr, tr_tok, sz_va, va_tok)
stats = {"slot": slot, "train_tokens": tr_tok, "train_docs": tr_docs, "val_tokens": va_tok, "val_docs": va_docs,
         "train_bytes": sz_tr, "val_bytes": sz_va, "bytes_equal_2x_tokens": True,
         "median_doc_tokens": int(np.median(L)), "mean_doc_tokens": round(float(L.mean()), 1), "p90_doc_tokens": int(np.percentile(L, 90)),
         "fit_whole_doc_incl_bos_eos": fit,
         "train_by_component": {k: {"docs": v[0], "tokens": v[1]} for k, v in comp_tr.items()},
         "components": comp_info, "seed": spec.get("seed", 1996), "assemble_wall_s": round(time.time() - t0, 1)}
json.dump(stats, open(f"{out_dir}/stats_{slot}.json", "w"), indent=1)
print(json.dumps({k: stats[k] for k in ("slot", "train_tokens", "train_docs", "val_tokens", "val_docs", "fit_whole_doc_incl_bos_eos", "train_by_component")}))
