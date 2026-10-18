#!/usr/bin/env python3
"""Backfill per-doc meta (shard,row,policy_version,persona_marker=False,scores,url) into screened JSONL written before the
metadata change, by joining on document id with the pinned source parquet. Usage: g1_backfill_meta_v1.py SCREENED.jsonl PARQUET NAME
Writes SCREENED.jsonl.new then replaces; adds {"meta_backfilled":true}. persona_marker=False is exact: persona-matching docs were
dropped by the old screen and are re-admitted separately (*_persona.jsonl)."""
import json, sys
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_screen_pretrain_v1 as PS
src, pqf, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
cols = [c for c in ("id", "edu_score", "edu_int_score", "fasttext_score", "language_score", "url", "metadata", "token_length", "audience", "format") if c in pq.ParquetFile(pqf).schema_arrow.names]
info = {}; i = 0
for b in pq.ParquetFile(pqf).iter_batches(batch_size=20000, columns=cols):
    d = b.to_pydict(); n = len(d.get(cols[0], []))
    for k in range(n):
        i += 1; rid = d["id"][k] if "id" in d and d["id"][k] else i
        e = {"row": i}
        for c in ("edu_score", "edu_int_score", "fasttext_score", "language_score", "token_length", "audience", "format"):
            if c in d and d[c][k] is not None: e[c] = d[c][k]
        url = d["url"][k] if "url" in d else None
        if not url and "metadata" in d and d["metadata"][k]:
            m = d["metadata"][k]
            if isinstance(m, str):
                try: m = json.loads(m)
                except Exception: m = {}
            url = (m or {}).get("url")
        if url: e["origin_url"] = str(url)[:1024]
        info[str(rid)] = e
out = src.with_suffix(".jsonl.new"); n = miss = 0
with src.open(encoding="utf8") as f, out.open("w", encoding="utf8") as o:
    for l in f:
        r = json.loads(l); key = r["id"].split(":", 1)[1]; e = info.get(key)
        if e is None: miss += 1; e = {}
        r["meta"] = {"shard": pqf.name, "policy_version": PS.RULE_VERSION, "screen_variant": "persona-flag-v2", "persona_marker": False, "meta_backfilled": True, **e}
        o.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
out.replace(src); print(src.name, n, "rows, unmatched ids:", miss)
