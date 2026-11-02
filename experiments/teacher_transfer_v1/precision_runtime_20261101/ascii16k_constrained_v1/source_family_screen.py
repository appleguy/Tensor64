"""Metadata-only screening of train-role ASCII panel's family disjointness.

No raw text, source IDs, source label values or row-level receipts are emitted.
"""
from collections import Counter
import json
from pathlib import Path
import run as ref

OUT=ref.OUT/"SOURCE_FAMILY_SCREEN_V1.json"
if OUT.exists():
    raise FileExistsError("Write-once receipt already exists")
if ref.sha(ref.CORPUS)!=ref.CORPUS_HASH:
    raise ValueError("Source SHA drift")
data=[json.loads(s) for s in ref.CORPUS.read_text(encoding="utf-8").splitlines() if s.strip()]
if len(data)!=713:
    raise ValueError("Panel size changed")
keys=sorted(set().union(*(x.keys() for x in data)))
fields=[k for k in keys if any(token in k.lower() for token in
       ("source","family","origin","group","document","dataset","composition","lineage","hmac"))]
report={"schema":"t64-713-ascii-source-metadata-screen-v1",
        "source_sha256":ref.CORPUS_HASH,
        "docs":len(data),
        "non_private_field_keys":keys,
        "candidate_lineage_field_names":fields,
        "lineage_fields":{},
        "contains_original_strings":False}
for name in fields:
    a=[x.get(name) for x in data]
    present=[v for v in a if v is not None]
    def stable(v):
        return json.dumps(v,sort_keys=True,ensure_ascii=False)
    de={stable(x.get(name)) for x in data if x["diagnostic_split"]=="design" and x.get(name) is not None}
    ho={stable(x.get(name)) for x in data if x["diagnostic_split"]=="holdout" and x.get(name) is not None}
    report["lineage_fields"][name]={"non_null":len(present),
        "distinct_design":len(de),"distinct_diagnostic":len(ho),
        "overlap_distinct_labels":len(de&ho),
        "null_rows":len(data)-len(present)}
with OUT.open("x",encoding="utf-8") as f:
    json.dump(report,f,sort_keys=True,indent=2)
    f.write("\n")
print("SOURCE_FAMILY_SCREEN",json.dumps({"sha256":ref.sha(OUT),"keys":keys,
       "lineage":report["lineage_fields"]},sort_keys=True))
