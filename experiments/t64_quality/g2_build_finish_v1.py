#!/usr/bin/env python3
"""Finish a g2_build_root_v1 build that died after the sidecar npy files were written but before groups.tsv / registries /
build_manifest.json (Windows memmap-lock on cluster.raw, 2026-10-20). Reconstructs the two in-memory maps (source groups, shards) by
scanning docmeta.jsonl in order (same first-appearance assignment as the builder) and PROVES them against the written metadata.npy
(source_group_id, shard_id) for every document before moving files and writing the manifest.
Usage: g2_build_finish_v1.py OUT_ROOT TOKENIZER_DIR REGISTRY.json FILE_ORDER.txt"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_document_disjoint_corpus_v2 import sha_file
from g2_build_root_v1 import META
out, tok, regp, order = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
tmp = out / ".tmp"; reg = json.loads(regp.read_text()); files_in = [x for x in order.read_text().split() if x]
fam = "general"; src_ids = {s["name"]: i for i, s in enumerate(reg["sources"])}
def P(name): return tmp / name if (tmp / name).exists() else out / name  # idempotent: files may already be moved
M = np.load(P(f"{fam}.doc_spans.metadata.npy"), mmap_mode="r"); nd = len(M)
L = np.load(P(f"{fam}.doc_spans.length.npy"), mmap_mode="r")
assert len(L) == nd and M.dtype == META
groups, shard_ids = {}, {}
gid_arr = np.zeros(nd, "<u4"); sid_arr = np.zeros(nd, "<u4"); sid_src = np.zeros(nd, "<u4")
n = 0
with P("docmeta.jsonl").open(encoding="utf8") as f:
    for l in f:
        d = json.loads(l); assert d["doc_ordinal"] == n
        g = d["source_group"]; gid_arr[n] = (groups.setdefault(g, len(groups) + 1) if g else 0)
        srcname = d["id"].split(":")[0]; sid_arr[n] = shard_ids.setdefault((srcname, d["shard"]), len(shard_ids)); sid_src[n] = src_ids[srcname]
        n += 1
assert n == nd, (n, nd)
CH = 1 << 22
for i in range(0, nd, CH):
    blk = M[i:i + CH]
    assert (blk["source_group_id"] == gid_arr[i:i + CH]).all(), "group id mismatch"
    assert (blk["shard_id"] == sid_arr[i:i + CH]).all(), "shard id mismatch"
    assert (blk["source_id"] == sid_src[i:i + CH]).all(), "source id mismatch"
print("maps verified against metadata.npy for", nd, "docs;", len(groups), "groups,", len(shard_ids), "shards", flush=True)
off = int(L.sum()); del M, L, blk
import gc; gc.collect()
with (out / "groups.tsv").open("w", encoding="utf8") as f:
    f.write("source_group_id\tgroup_string\n")
    for g, i in groups.items(): f.write(f"{i}\t{g}\n")
srcs = [{"source_id": i, **s} for i, s in enumerate(reg["sources"])]
shards = [{"shard_id": i, "source_id": src_ids[k[0]], "filename": k[1], "lfs_sha256": reg["shards"].get(k[0] + "/" + k[1], reg["shards"].get(k[1], {})).get("lfs_sha256")} for k, i in shard_ids.items()]
if any(not x["lfs_sha256"] for x in shards): sys.exit("shard without pinned LFS sha256: " + str([x["filename"] for x in shards if not x["lfs_sha256"]][:5]))
for t_ in ("start.raw", "length.raw", "meta.raw", "cluster.raw", "pos2ord.npy"): (tmp / t_).unlink(missing_ok=True)
for p in list(tmp.iterdir()): p.rename(out / p.name)
tmp.rmdir()
files = {p.name: sha_file(p) for p in sorted(out.iterdir())}
man = {"schema": "t64-document-superset-root-v1", "pretrain_only": True, "family": fam, "docs": nd, "tokens": off,
       "tokenizer": {"vocab_size": 8192, "dtype": "uint16", "sha256": sha_file(tok / "tokenizer.json")},
       "document_index": {"schema": "t64-document-binary-index-v1"}, "files": files,
       "registries": {"sources": srcs, "shards": shards, "policy_screens": [{"policy_screen_version": 1, **reg["policy"]}], "source_groups": {"path": "groups.tsv", "sha256": files["groups.tsv"]}},
       "input_files": files_in, "val_ppm": 30000, "salt_sha256": hashlib.sha256("t64-v2-1996".encode()).hexdigest(), "content_exported_in_git": False,
       "finished_by": "g2_build_finish_v1.py"}
(out / "build_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
print("ROOT", nd, "docs", off, "tokens")
