"""Estimate eligible ASCII excerpts and rights metadata without emitting text."""
import json
from pathlib import Path
from collections import Counter
ROOT=Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013")
a=ROOT/"normalized_250k_v3"
b=ROOT/"normalized_reference_math_sft_v3"
paths={"fineweb":a/"fineweb_dedup0.jsonl","dclm":a/"dclm_edu0.jsonl",
       "cosmopedia":a/"cosmopedia0.jsonl","finemath":b/"finemath0.jsonl",
       "wikipedia":b/"wikipedia_en0.jsonl"}
for name,path in paths.items():
    totals=Counter()
    flags=Counter()
    distinct_groups=set()
    with path.open(encoding="utf-8") as f:
        for i,line in enumerate(f):
            if i==5000:break
            d=json.loads(line)
            text=d.get("text")
            totals["rows"]+=1
            if isinstance(text,str):
                if len(text)>=512:totals["long"]+=1
                if text[:2048].isascii() and len(text[:2048])>=512:
                    totals["strict_ascii_prefix_2048"]+=1
                if text[:1024].isascii() and len(text[:1024])>=512:
                    totals["strict_ascii_prefix_1024"]+=1
            for k in ("rights_status","source_license"):
                if isinstance(d.get(k),str):
                    flags[(k,d[k])]+=1
            if isinstance(d.get("source_group"),str):
                distinct_groups.add(d["source_group"])
    print(json.dumps({"source":name,"counts":dict(totals),
        "rights_and_licenses":{str(k):v for k,v in flags.items()},
        "distinct_source_groups_in_sample":len(distinct_groups)},sort_keys=True))
