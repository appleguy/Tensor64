#!/usr/bin/env python3
"""parquet_to_jsonl.py IN.parquet OUT.jsonl PREFIX -> {id,text} lines (text column only)."""
import sys, json, pyarrow.parquet as pq
src, dst, pre = sys.argv[1:4]
pf = pq.ParquetFile(src)
print(pf.schema_arrow.names, pf.metadata.num_rows, flush=True)
n = 0
with open(dst, "w") as o:
    for b in pf.iter_batches(batch_size=20000, columns=["text"]):
        for t in b.column("text").to_pylist():
            if t: o.write(json.dumps({"id": f"{pre}:{n}", "text": t}) + "\n")
            n += 1
print(pre, n)
