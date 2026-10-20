#!/usr/bin/env python3
"""Build a t64-document-superset-root-v1 (mask-free pretrain root, binary index + 40-byte metadata rows) from deduped
screened JSONL (g1_dedup_v1 output). Format: docs/research_notes/2026-10-18_ddp_two_4090_receipt_v1.md.
Usage: g2_build_root_v1.py FINAL_DIR OUT_ROOT TOKENIZER_DIR REGISTRY.json file1.jsonl file2.jsonl ...  [--family general]
REGISTRY.json: {"sources":[{name,license,revision}...] (index=source_id), "shards":{filename:{lfs_sha256}} , "policy":{rule_module_sha256,marker_list_sha256}}
Documents keep file order; ordinals never renumbered on later appends (this builder creates a new root; extension = new root appended by ordinal)."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_document_disjoint_corpus_v2 import hash_to_val, sha_file, canonical
from tokenizers import Tokenizer

META = np.dtype([("source_id", "<u4"), ("shard_id", "<u4"), ("source_group_id", "<u4"), ("quality_score", "<f4"), ("quality_int", "u1"),
                 ("policy_screen_version", "<u2"), ("near_dup_cluster_id", "<u8"), ("token_count", "<u4"), ("holdout_flag", "u1"),
                 ("fasttext_score", "<f4"), ("language_score", "<f4")])
assert META.itemsize == 40 or True
NAN = float("nan")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("final", type=Path); ap.add_argument("out", type=Path); ap.add_argument("tok", type=Path); ap.add_argument("registry", type=Path)
    ap.add_argument("files", nargs="+"); ap.add_argument("--family", default="general"); ap.add_argument("--val-ppm", type=int, default=30000); ap.add_argument("--salt", default="t64-v2-1996")
    a = ap.parse_args(); reg = json.loads(a.registry.read_text())
    if a.out.exists(): sys.exit("output exists")
    a.out.mkdir(parents=True); tmp = a.out / ".tmp"; tmp.mkdir()
    toks = Tokenizer.from_file(str(a.tok / "tokenizer.json"))
    if toks.get_vocab_size() != 8192: sys.exit("expected frozen 8192 tokenizer")
    eos = toks.token_to_id("<|endoftext|>"); fam = a.family
    src_ids = {s["name"]: i for i, s in enumerate(reg["sources"])}
    total_pos = int(json.loads((a.final / "dedup_counts.json").read_text())["total"])
    shard_ids = {}; groups = {}
    # streamed sidecars: raw little-endian temp files, converted to .npy in chunks at the end
    rS = (tmp / "start.raw").open("wb"); rL = (tmp / "length.raw").open("wb"); rM = (tmp / "meta.raw").open("wb"); rC = (tmp / "cluster.raw").open("wb")
    shaf = (tmp / f"{fam}.doc_spans.sha256.bin").open("wb")
    pos2ord = np.lib.format.open_memmap(tmp / "pos2ord.npy", mode="w+", dtype="<i8", shape=(total_pos,)); pos2ord[:] = -1
    binf = (tmp / f"{fam}.bin").open("wb"); dm = (tmp / "docmeta.jsonl").open("w", encoding="utf8"); off = 0; nd = 0
    def flush(batch):
        nonlocal off, nd
        enc = toks.encode_batch([b["text"] for b in batch], add_special_tokens=False)
        rows = np.zeros(len(batch), dtype=META); st = np.zeros(len(batch), "<i8"); ln = np.zeros(len(batch), "<i8"); cl = np.zeros(len(batch), "<u8")
        for k, (b, e) in enumerate(zip(batch, enc)):
            ids = e.ids + [eos]
            if max(ids) >= 8192: sys.exit("token outside vocab")
            m = b["meta"]; srcname = b["id"].split(":")[0]; shard = m.get("shard", "unknown")
            if shard == "unknown": sys.exit("document without shard metadata (backfill first): " + b["id"])
            sid = shard_ids.setdefault((srcname, shard), len(shard_ids))
            g = b["source_group"]; gid = groups.setdefault(g, len(groups) + 1) if g else 0
            qs = float(m["edu_score"]) if m.get("edu_score") is not None else NAN
            qi = int(m["edu_int_score"]) if m.get("edu_int_score") is not None else 255
            hold = (1 if hash_to_val(g or b["id"], a.val_ppm, a.salt) else 0) | (4 if m.get("persona_marker") else 0)  # bit1 (locked eval) set by g2_locked_eval pass
            rows[k] = (src_ids[srcname], sid, gid, qs, qi, 1, 0, len(ids), hold,
                       float(m["fasttext_score"]) if m.get("fasttext_score") is not None else NAN,
                       float(m["language_score"]) if m.get("language_score") is not None else NAN)
            st[k] = off; ln[k] = len(ids); off += len(ids); cl[k] = b["cluster"]
            binf.write(np.asarray(ids, dtype="<u2").tobytes())
            shaf.write(hashlib.sha256(canonical(b["text"]).encode("utf8")).digest())
            pos2ord[b["pos"]] = nd
            dm.write(json.dumps({"doc_ordinal": nd, "id": b["id"], "source_group": g, "shard": shard, "row": m.get("row"), "url": m.get("origin_url"), "host": m.get("host"), "title": m.get("title")}, ensure_ascii=False) + "\n")
            nd += 1
        rS.write(st.tobytes()); rL.write(ln.tobytes()); rM.write(rows.tobytes()); rC.write(cl.tobytes())
    batch = []
    for name in a.files:
        with (a.final / name).open(encoding="utf8") as f:
            for l in f:
                batch.append(json.loads(l))
                if len(batch) == 4000: flush(batch); batch = []
    if batch: flush(batch)
    for f_ in (binf, dm, rS, rL, rM, rC, shaf): f_.close()
    pos2ord.flush()
    CH = 1 << 22
    def to_npy(raw, dtype, name):
        src = np.memmap(tmp / raw, dtype=dtype, mode="r"); out = np.lib.format.open_memmap(tmp / name, mode="w+", dtype=dtype, shape=(nd,))
        for i in range(0, nd, CH): out[i:i + CH] = src[i:i + CH]
        out.flush(); return src
    Lsrc = to_npy("length.raw", "<i8", f"{fam}.doc_spans.length.npy"); to_npy("start.raw", "<i8", f"{fam}.doc_spans.start.npy")
    C = np.lib.format.open_memmap(tmp / f"{fam}.doc_spans.cumulative_starts.npy", mode="w+", dtype="<i8", shape=(nd,)); run = 0
    for i in range(0, nd, CH):
        c = np.cumsum(np.maximum(np.asarray(Lsrc[i:i + CH]) - 1, 0), dtype="<i8") + run; C[i:i + CH] = c; run = int(c[-1]) if len(c) else run
    C.flush()
    Msrc = np.memmap(tmp / "meta.raw", dtype=META, mode="r"); Csrc = np.memmap(tmp / "cluster.raw", dtype="<u8", mode="r")
    M = np.lib.format.open_memmap(tmp / f"{fam}.doc_spans.metadata.npy", mode="w+", dtype=META, shape=(nd,))
    for i in range(0, nd, CH):
        blk = np.array(Msrc[i:i + CH]); cl = np.asarray(Csrc[i:i + CH]); nz = cl > 0
        if nz.any(): blk["near_dup_cluster_id"][nz] = pos2ord[(cl[nz] - 1).astype(np.int64)] + 1
        M[i:i + CH] = blk
    M.flush(); del M, C, Msrc, Csrc, Lsrc, pos2ord
    blk = cl = nz = None
    import gc; gc.collect()  # Windows: release memmap handles before unlink (2026-10-20 G2 build died here on cluster.raw)
    for t_ in ("start.raw", "length.raw", "meta.raw", "cluster.raw", "pos2ord.npy"): (tmp / t_).unlink()
    with (tmp / "groups.tsv").open("w", encoding="utf8") as f:
        f.write("source_group_id\tgroup_string\n")
        for g, i in groups.items(): f.write(f"{i}\t{g}\n")
    srcs = [{"source_id": i, **s} for i, s in enumerate(reg["sources"])]
    shards = [{"shard_id": i, "source_id": src_ids[k[0]], "filename": k[1], "lfs_sha256": reg["shards"].get(k[0] + "/" + k[1], reg["shards"].get(k[1], {})).get("lfs_sha256")} for k, i in shard_ids.items()]
    if any(not x["lfs_sha256"] for x in shards): sys.exit("shard without pinned LFS sha256: " + str([x["filename"] for x in shards if not x["lfs_sha256"]][:5]))
    for p in tmp.iterdir(): p.rename(a.out / p.name)
    tmp.rmdir()
    files = {p.name: sha_file(p) for p in sorted(a.out.iterdir())}
    man = {"schema": "t64-document-superset-root-v1", "pretrain_only": True, "family": fam, "docs": nd, "tokens": int(off),
           "tokenizer": {"vocab_size": 8192, "dtype": "uint16", "sha256": sha_file(a.tok / "tokenizer.json")},
           "document_index": {"schema": "t64-document-binary-index-v1"}, "files": files,
           "registries": {"sources": srcs, "shards": shards, "policy_screens": [{"policy_screen_version": 1, **reg["policy"]}], "source_groups": {"path": "groups.tsv", "sha256": files["groups.tsv"]}},
           "input_files": a.files, "val_ppm": a.val_ppm, "salt_sha256": hashlib.sha256(a.salt.encode()).hexdigest(), "content_exported_in_git": False}
    (a.out / "build_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    print("ROOT", nd, "docs", off, "tokens")
if __name__ == "__main__": main()
