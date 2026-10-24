#!/usr/bin/env python3
"""G2 stage B (native Windows/Mac): exact-hash pass + cross-source MinHash-LSH near-dedup over screened JSONL.

Same MinHash signatures/bands as g1_dedup_v1 (112 perms, 5-word shingles, 14 bands x 8 rows, ~0.72 Jaccard), so G1 and G2 are deduped the
same way. Keep rule (deterministic, recorded): files are given in SOURCE-PRIORITY order and rows keep file order, so the survivor is the
earliest (priority, then lowest global ordinal) document. Pass A (parallel, resumable) writes per-file signature / exact-hash / byte-offset
arrays into SCRATCH; pass B finds exact dups (normalized-text xxh64) then LSH dups among exact survivors; pass C writes final/<name>.jsonl
(same schema as g1_dedup_v1, so g2_build_root_v1 reads it) plus dropped.tsv (cluster manifest), dedup_counts.json (with stage timings, peak RAM,
scratch bytes) and pairs_sample.json (sampled dropped/canonical pairs with exact shingle Jaccard for the false-positive rate).
Usage: g2_dedup_v2.py SCREENED_DIR FINAL_DIR SCRATCH_DIR [--workers 6] [--limit-rows N] [--pairs 50] file1.jsonl file2.jsonl ...
--limit-rows N keeps only the first N rows of each file (pilot); pilot and full runs use the same code path."""
import argparse, json, os, random, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import xxhash

WORD = re.compile(r"\w+")
# MinHash recomputed here from the text (screen-time "sig" ignored): g1_screen_v1 used P=2^61-1 with 31-bit hashes and multipliers < 2^31, so
# (h*A+B) % P never wrapped, every permutation had the same order, and unrelated docs sharing their smallest shingle collided in all bands
# (measured FP 19/20 in a pilot). Here P = 2^31-1 gives real pseudo-random permutations (products < 2^62 fit uint64).
NPERM, BANDS = 112, 14
_rng = np.random.RandomState(1996)
_P = np.uint64((1 << 31) - 1)
_A = _rng.randint(1, (1 << 31) - 1, NPERM).astype(np.uint64)
_B = _rng.randint(0, (1 << 31) - 1, NPERM).astype(np.uint64)


def signature2(text):
    w = WORD.findall(text.lower())
    if len(w) < 5:
        w = w + ["\x00pad"] * (5 - len(w)) if w else ["\x00empty"] * 5
    hs = np.array([xxhash.xxh64_intdigest(" ".join(w[i:i + 5]).encode("utf-8")) & 0x7FFFFFFF for i in range(len(w) - 4)], dtype=np.uint64) % _P
    mins = ((hs[:, None] * _A[None, :] + _B[None, :]) % _P).min(axis=0)
    r = NPERM // BANDS
    return [int(xxhash.xxh64_intdigest(mins[b * r:(b + 1) * r].tobytes())) for b in range(BANDS)]
WS = re.compile(r"\s+")


def norm_hash(text):
    return xxhash.xxh64_intdigest(WS.sub(" ", text.lower()).strip().encode("utf-8"))


def shingles(text):
    w = WORD.findall(text.lower())
    return {" ".join(w[i:i + 5]) for i in range(len(w) - 4)} if len(w) >= 5 else {" ".join(w)}


VERIFY_BATCH_PAIRS, VERIFY_BATCH_CHARS = 256, 8 << 20


def jaccard_batch(texts):
    """Exact shingle Jaccard for [(text_a, text_b)]; the Rust adapter replaces this with a parallel batch call (same order, same values)."""
    out = []
    for ta, tb in texts:
        sa, sb = shingles(ta), shingles(tb)
        out.append(len(sa & sb) / max(1, len(sa | sb)))
    return out


def verify_chunks(positions, canon_near, row):
    """Yield ([pos], [(text, canon_text)]) in candidate order, bounded by pair count and characters."""
    ps, ts, chars = [], [], 0
    for p in positions:
        ta, tb = row(int(p))["text"], row(int(canon_near[p]))["text"]
        ps.append(p); ts.append((ta, tb)); chars += len(ta) + len(tb)
        if len(ps) >= VERIFY_BATCH_PAIRS or chars >= VERIFY_BATCH_CHARS:
            yield ps, ts
            ps, ts, chars = [], [], 0
    if ps:
        yield ps, ts


def pass_a(args):
    src, scratch, name, limit = args
    out = Path(scratch) / (name + ".npz")
    if out.exists():
        z = np.load(out)
        return name, int(len(z["ex"]))
    sig, ex, off, srcs = [], [], [], []
    pos = 0
    with (Path(src) / name).open("rb") as f:
        while True:
            o = f.tell()
            l = f.readline()
            if not l or (limit and len(sig) >= limit):
                break
            r = json.loads(l)
            sig.append(signature2(r["text"])); ex.append(norm_hash(r["text"])); off.append(o)
    tmp = Path(scratch) / (name + ".tmp.npz")
    np.savez(tmp, sig=np.array(sig, dtype=np.uint64), ex=np.array(ex, dtype=np.uint64), off=np.array(off, dtype=np.uint64))
    tmp.replace(out)
    return name, len(sig)


def pass_c(args):
    src, dst, name, limit, keep, base, canon_for = args
    kept = dropped = chars = 0
    with (Path(dst) / name).open("w", encoding="utf8") as out, (Path(src) / name).open(encoding="utf8") as f:
        for i, l in enumerate(f):
            if limit and i >= limit:
                break
            if not keep[i]:
                dropped += 1
                continue
            r = json.loads(l)
            pos = base + i
            out.write(json.dumps({"text": r["text"], "id": r["id"], "source_group": r["source_group"], "meta": r.get("meta", {}), "pos": pos,
                                  "cluster": canon_for.get(pos, 0)}, ensure_ascii=False) + "\n")
            kept += 1; chars += len(r["text"])
    return name, kept, dropped, chars


def peak_rss_gb():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / (1 << 30 if sys.platform == "darwin" else 1 << 20), 2)
    except ImportError:
        try:
            import psutil
            return round(psutil.Process().memory_info().peak_wset / (1 << 30), 2)
        except Exception:
            import ctypes
            from ctypes import wintypes
            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t)] + [(n, ctypes.c_size_t) for n in ("WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
            ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return round(pmc.PeakWorkingSetSize / (1 << 30), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("scratch")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit-rows", type=int, default=0); ap.add_argument("--pairs", type=int, default=50); ap.add_argument("--verify-jaccard", type=float, default=0.7); ap.add_argument("--write-from", type=int, default=0, help="only write final jsonl for files with index >= N (earlier files act as already-published priority corpus)")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    src, dst, scratch = Path(a.src), Path(a.dst), Path(a.scratch)
    dst.mkdir(parents=True, exist_ok=True); scratch.mkdir(parents=True, exist_ok=True)
    T = {}; t0 = time.time()

    with ProcessPoolExecutor(a.workers) as ex:
        sizes = dict(ex.map(pass_a, [(str(src), str(scratch), n, a.limit_rows) for n in a.files]))
    T["pass_a_s"] = round(time.time() - t0); t1 = time.time()
    sig = np.concatenate([np.load(scratch / (n + ".npz"))["sig"] for n in a.files])
    exh = np.concatenate([np.load(scratch / (n + ".npz"))["ex"] for n in a.files])
    n = len(exh)
    base = np.cumsum([0] + [sizes[x] for x in a.files])
    print("docs", n, flush=True)

    GO = os.environ.get("T64_GO_LSH")  # path to go/lshband binary: parallel banding + verify (parity-tested)
    if GO:
        import tempfile
        lsh_dir = Path(os.environ.get("T64_GO_LSH_OUT", str(scratch / "lsh_out"))); lsh_dir.mkdir(parents=True, exist_ok=True)
        lst = lsh_dir / "files.txt"; lst.write_text("\n".join(a.files))
        if not (os.environ.get("T64_GO_REUSE") and (lsh_dir / "canon_near.npy").exists()):  # REUSE: same inputs, skip recompute
            subprocess.run([GO, "band", "-scratch", str(scratch), "-list", str(lst), "-out", str(lsh_dir)], check=True)
        exact_dup = np.load(lsh_dir / "exact_dup.npy"); canon_exact = np.load(lsh_dir / "canon_exact.npy")
        near_dup = np.load(lsh_dir / "near_dup.npy"); canon_near = np.load(lsh_dir / "canon_near.npy")
        print("exact duplicates", int(exact_dup.sum()), flush=True)
        T["exact_s"] = round(time.time() - t1); t2 = time.time(); S = sig = None
    else:
        # exact pass: first occurrence of each normalized-text hash survives
        _, first = np.unique(exh, return_index=True)
        exact_dup = np.ones(n, bool); exact_dup[first] = False
        canon_exact = np.full(n, -1, np.int64)
        u, fi, inv = np.unique(exh, return_index=True, return_inverse=True)
        canon_exact[:] = fi[inv]
        print("exact duplicates", int(exact_dup.sum()), flush=True)
        T["exact_s"] = round(time.time() - t1); t2 = time.time()

        # LSH among exact survivors; survivor ordinals map back to global positions
        sv = np.nonzero(~exact_dup)[0]
        S = sig[sv]
        dup = np.zeros(len(sv), bool); canon = np.full(len(sv), -1, np.int64)
        for b in range(S.shape[1]):
            u, fb, inv = np.unique(S[:, b], return_index=True, return_inverse=True)
            mask = np.ones(len(sv), bool); mask[fb] = False
            dup |= mask
            rep = fb[inv]
            m = mask & ((canon < 0) | (rep < canon)); canon[m] = rep[m]
        near_dup = np.zeros(n, bool); near_dup[sv[dup]] = True
        canon_near = np.full(n, -1, np.int64); canon_near[sv[dup]] = sv[canon[dup]]
    names_for = np.searchsorted(base, np.arange(n), side="right") - 1
    offs = {x: np.load(scratch / (x + ".npz"))["off"] for x in a.files}
    def row(pos):
        fi_ = int(names_for[pos]); name = a.files[fi_]; loc = pos - int(base[fi_])
        with (src / name).open("rb") as f:
            f.seek(int(offs[name][loc])); return json.loads(f.readline())
    # exact-Jaccard verification of LSH candidates (T64 rule: FP>5% in pilot): un-drop pairs below the threshold
    verified_out = 0; vj = []
    if a.verify_jaccard > 0:
        if GO:
            if not (os.environ.get("T64_GO_REUSE") and (lsh_dir / "jaccard.npy").exists()): subprocess.run([GO, "verify", "-scratch", str(scratch), "-list", str(lst), "-src", str(src), "-lsh", str(lsh_dir),
                            "-binary", os.environ["T64_GO_RUST"], "-out", str(lsh_dir / "jaccard.npy")], check=True)
            go_chunks = [(np.nonzero(near_dup)[0], np.load(lsh_dir / "jaccard.npy"))]
        for chunk in (go_chunks if GO else verify_chunks(np.nonzero(near_dup)[0], canon_near, row)):
            for p, j in zip(chunk[0], chunk[1] if GO else jaccard_batch(chunk[1])):
                vj.append(j)
                if j < a.verify_jaccard:
                    near_dup[p] = False; canon_near[p] = -1; verified_out += 1
        print("near duplicates after exact-Jaccard>=%.2f verify" % a.verify_jaccard, int(near_dup.sum()), "unflagged", verified_out, flush=True)
    T["verify_s"] = round(time.time() - t2)
    edges = [0, .1, .3, .5, .6, .7, 1.01]
    hist_all = np.histogram(vj, bins=edges)[0].tolist() if vj else []
    hist_unflagged = np.histogram([x for x in vj if x < a.verify_jaccard], bins=edges)[0].tolist() if vj else []
    print("verify jaccard hist bins", edges, "all", hist_all, "unflagged", hist_unflagged, flush=True)
    drop = exact_dup | near_dup
    print("near duplicates", int(near_dup.sum()), "total dropped", int(drop.sum()), flush=True)
    T["lsh_s"] = round(time.time() - t2)
    del S, sig

    # cluster ids: global ordinal + 1 of kept docs that absorbed any drop
    canon_final = np.where(exact_dup, canon_exact, canon_near)
    absorbing = np.unique(canon_final[drop & (canon_final >= 0)])
    abs_file = np.searchsorted(base, absorbing, side="right") - 1
    canon_by_file = [dict() for _ in a.files]
    for p, fi_ in zip(absorbing, abs_file): canon_by_file[int(fi_)][int(p)] = int(p) + 1

    # manifest + FP sample
    t3 = time.time()
    near_idx = np.nonzero(near_dup)[0]
    rng = random.Random(1996)
    sample = rng.sample(list(near_idx), min(a.pairs, len(near_idx))) if len(near_idx) else []
    pairs = []
    for p in sample:
        rp, rc = row(int(p)), row(int(canon_near[p]))
        sa, sb = shingles(rp["text"]), shingles(rc["text"])
        pairs.append({"dropped_pos": int(p), "canon_pos": int(canon_near[p]), "dropped_id": rp["id"], "canon_id": rc["id"],
                      "jaccard": round(len(sa & sb) / max(1, len(sa | sb)), 4)})
    fp = sum(1 for x in pairs if x["jaccard"] < 0.7)
    (dst / "pairs_sample.json").write_text(json.dumps({"pairs": pairs, "n": len(pairs), "below_0.7": fp,
                                                       "below_0.7_rate": round(fp / max(1, len(pairs)), 3)}, indent=1))
    with (dst / "dropped.tsv").open("w", encoding="utf8") as m:
        m.write("pos\tfile\treason\tcanon_pos\n")
        for p in np.nonzero(drop)[0]:
            m.write(f"{int(p)}\t{a.files[int(names_for[p])]}\t{'exact' if exact_dup[p] else 'minhash'}\t{int(canon_final[p])}\n")
    T["manifest_s"] = round(time.time() - t3); t4 = time.time()

    keeps = [~drop[int(base[i]):int(base[i + 1])] for i in range(len(a.files))]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(pass_c, [(str(src), str(dst), x, a.limit_rows, keeps[i], int(base[i]), canon_by_file[i])
                                   for i, x in enumerate(a.files) if i >= a.write_from]))
    T["write_s"] = round(time.time() - t4); T["total_s"] = round(time.time() - t0)
    counts = {x: {"kept": k, "dropped": d, "chars": c} for x, k, d, c in res}
    scratch_bytes = sum(p.stat().st_size for p in scratch.glob("*.npz"))
    (dst / "dedup_counts.json").write_text(json.dumps({
        "method": "exact normalized-text xxh64 first-occurrence, then MinHash 112 perms (xxh64 5-word shingles), 14 bands x 8 rows, first occurrence kept; keep rule = file (source-priority) order then lowest ordinal; cluster id = pre-dedup global ordinal+1 of kept docs that absorbed drops",
        "total": int(n), "exact_dropped": int(exact_dup.sum()), "minhash_dropped": int(near_dup.sum()), "kept": int((~drop).sum()),
        "files": counts, "timings": T, "peak_rss_gb": peak_rss_gb(), "scratch_bytes": scratch_bytes, "limit_rows": a.limit_rows,
        "verify_jaccard": a.verify_jaccard, "unflagged_by_verify": verified_out, "verify_hist_bins": edges, "verify_hist_all": hist_all, "verify_hist_unflagged": hist_unflagged, "fp_sample": {"n": len(pairs), "below_0.7": fp}}, indent=1))
    print(json.dumps({"timings": T, "peak_rss_gb": peak_rss_gb(), "scratch_bytes": scratch_bytes, "kept": int((~drop).sum()), "fp": [fp, len(pairs)]}))


if __name__ == "__main__":
    main()
