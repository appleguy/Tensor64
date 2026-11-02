"""Private source metadata only. No raw strings or row IDs leave host."""
from pathlib import Path
from collections import Counter
import json
R=Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013")
a=R/"normalized_250k_v3"
b=R/"normalized_reference_math_sft_v3"
d={"fineweb":a/"fineweb_dedup0.jsonl",
   "dclm":a/"dclm_edu0.jsonl",
   "cosmopedia":a/"cosmopedia0.jsonl",
   "smoltalk":a/"smoltalk_train0.jsonl",
   "wikipedia":b/"wikipedia_en0.jsonl",
   "finemath":b/"finemath0.jsonl",
   "ultrachat":b/"ultrachat_sft0.jsonl"}
for label,p in d.items():
    types={}
    lengths=Counter()
    roles=Counter()
    with p.open(encoding="utf-8") as f:
        for i,line in enumerate(f):
            if i>=250:break
            row=json.loads(line)
            for key,val in row.items():
                types.setdefault(key,set()).add(type(val).__name__)
                if key in ("text","content","messages") and isinstance(val,(str,list)):
                    lengths[key]+=len(val)
                if key in ("role","split","source_role","family") and isinstance(val,str):
                    roles[(key,val)]+=1
    print(json.dumps({"dataset":label,"sampled":min(i+1,250),
                      "fields":{k:sorted(v) for k,v in types.items()},
                      "mean_text_field_lengths":{k:round(v/min(i+1,250),1) for k,v in lengths.items()},
                      "roles":dict((str(k),v) for k,v in roles.items())},sort_keys=True))
