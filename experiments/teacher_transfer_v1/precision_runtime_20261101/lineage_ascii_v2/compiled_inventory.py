"""Read metadata-only subsets of WRX compiled training streams, no text/IDs."""
from pathlib import Path
from collections import Counter
import json
from itertools import islice
ROOT=Path(r"E:\Tensor64\corpus-cache\compiled\english_facts_refined_v2")
for name in ("train_general","train_reasoning","val_general","val_reasoning"):
    file=ROOT/(name+".doc_spans.jsonl")
    fields=Counter()
    group=Counter()
    role=Counter()
    first={}
    distinct={}
    n=0
    with file.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row=json.loads(line)
            n+=1
            if not first:
                first={k:type(v).__name__ for k,v in row.items()}
            fields.update(row.keys())
            for k in ("source","source_group","source_family","dataset","dataset_id","origin","role","split","family","source_dataset"):
                if k in row and isinstance(row[k],str) and len(row[k])<180:
                    if k in ("role","split"):
                        role[(k,row[k])]+=1
                    else:
                        group[(k,row[k])]+=1
            if n>=25000:
                break
    print(json.dumps({"data":name,"first25k_or_fewer":n,"first_types":first,
                      "field_counts":dict(fields),
                      "coarse_groups_top":group.most_common(35),
                      "roles":dict((str(k),v) for k,v in role.items())},sort_keys=True))
