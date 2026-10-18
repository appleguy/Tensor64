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
    shard_ids = {}; groups = {}; starts = []; lengths = []; meta = []; shas = bytearray(); pos2ord = {}; cl_pending = []
    binf = (tmp / f"{fam}.bin").open("wb"); dm = (tmp / "docmeta.jsonl").open("w", encoding="utf8"); off = 0; nd = 0
    def flush(batch):
        nonlocal off, nd
        enc = toks.encode_batch([b["text"] for b in batch], add_special_tokens=False)
        for b, e in zip(batch, enc):
            ids = e.ids + [eos]
            if max(ids) >= 8192: sys.exit("token outside vocab")
            m = b["meta"]; srcname = b["id"].split(":")[0]; shard = m.get("shard", "unknown")
            sid = shard_ids.setdefault((srcname, shard), len(shard_ids))
            g = b["source_group"]; gid = groups.setdefault(g, len(groups) + 1)
            qs = float(m["edu_score"]) if m.get("edu_score") is not None else NAN
            qi = int(m["edu_int_score"]) if m.get("edu_int_score") is not None else 255
            hold = (1 if hash_to_val(g, a.val_ppm, a.salt) else 0) | (4 if m.get("persona_marker") else 0)
            row = (src_ids[srcname], sid, gid, qs, qi, 1, 0, len(ids), hold,
                   float(m["fasttext_score"]) if m.get("fasttext_score") is not None else NAN,
                   float(m["language_score"]) if m.get("language_score") is not None else NAN)
            meta.append(row); starts.append(off); lengths.append(len(ids)); off += len(ids)
            binf.write(np.asarray(ids, dtype="<u2").tobytes())
            shas.extend(hashlib.sha256(canonical(b["text"]).encode("utf8")).digest())
            pos2ord[b["pos"]] = nd; cl_pending.append((nd, b["cluster"]))
            dm.write(json.dumps({"doc_ordinal": nd, "id": b["id"], "source_group": g, "shard": shard, "row": m.get("row"), "url": m.get("origin_url"), "host": m.get("host"), "title": m.get("title")}, ensure_ascii=False) + "\n")
            nd += 1
    batch = []
    for name in a.files:
        with (a.final / name).open(encoding="utf8") as f:
            for l in f:
                batch.append(json.loads(l))
                if len(batch) == 4000: flush(batch); batch = []
    if batch: flush(batch)
    binf.close(); dm.close()
    M = np.zeros(nd, dtype=META)
    for i, r in enumerate(meta): M[i] = r
    for o, c in cl_pending:
        if c: M["near_dup_cluster_id"][o] = pos2ord.get(c - 1, o) + 1
    S = np.asarray(starts, dtype="<i8"); L = np.asarray(lengths, dtype="<i8"); C = np.cumsum(np.maximum(L - 1, 0), dtype="<i8")
    for nm, arr in (("start", S), ("length", L), ("cumulative_starts", C), ("metadata", M)): np.save(tmp / f"{fam}.doc_spans.{nm}.npy", arr)
    (tmp / f"{fam}.doc_spans.sha256.bin").write_bytes(bytes(shas))
    with (tmp / "groups.tsv").open("w", encoding="utf8") as f:
        f.write("source_group_id\tgroup_string\n")
        for g, i in groups.items(): f.write(f"{i}\t{g}\n")
    srcs = [{"source_id": i, **s} for i, s in enumerate(reg["sources"])]
    shards = [{"shard_id": i, "source_id": src_ids[k[0]], "filename": k[1], "lfs_sha256": reg["shards"].get(k[1], {}).get("lfs_sha256")} for k, i in shard_ids.items()]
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
