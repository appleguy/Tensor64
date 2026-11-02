"""WRX-only read-only inventory: private row keys, counts, no text or IDs printed."""
from pathlib import Path
import json
import hashlib
from collections import Counter
import os
if os.name == "nt":
    ROOT=Path(r"N:\Tensor64-Private\working\training_panel")
    ASCII=Path(r"F:\Tensor64-TeacherEval\TOKENIZER_COMPARISON_ASCII_20261101\ascii_only_train_role_713.jsonl")
else:
    ROOT=Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
    ASCII=ROOT/"distillation_tokenizer_20261022/ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl"
FILES={
    "common_train": ROOT/"distillation_tokenizer_20261022/common_train.jsonl",
    "original_docs": ROOT/"distillation_tokenizer_20261022/selected_original_docs.jsonl",
    "ascii_713": ASCII,
    "native_train_spans": ROOT/"ultra16k_native_20261030_v3/direct/train_ultra.doc_spans.jsonl",
    "native_train_manifest": ROOT/"ultra16k_native_20261030_v3/direct/native_manifest.json",
    "sco309_reviewed_train": ROOT/"convention_sco309_20261030/ASSISTANT_REVIEWED_PANEL_v1/train.jsonl",
    "sco309_reviewed_sources": ROOT/"convention_sco309_20261030/ASSISTANT_REVIEWED_PANEL_v1/sources.jsonl",
}
def report(name,path):
    if not path.exists():
        print(json.dumps({"alias":name,"exists":False}))
        return
    size=path.stat().st_size
    digest=hashlib.sha256()
    stats=Counter()
    types={}
    n=0
    role=Counter()
    ascii_text=0
    text_fields=Counter()
    with path.open("rb") as raw:
        for block in iter(lambda:raw.read(4*1024*1024),b""):
            digest.update(block)
    if path.suffix==".jsonl":
        with path.open("r",encoding="utf-8-sig") as inp:
            for line in inp:
                if not line.strip(): continue
                d=json.loads(line)
                n+=1
                if not isinstance(d,dict):
                    stats["non_dict"]+=1
                    continue
                for k,v in d.items():
                    stats[k]+=1
                    types.setdefault(k,set()).add(type(v).__name__)
                for k in ("source_role","role","split","diagnostic_split","text_role"):
                    if k in d and isinstance(d[k],str):
                        role[(k,d[k])]+=1
                for k in ("text","content","prompt","completion","response","source_text"):
                    if isinstance(d.get(k),str):
                        text_fields[k]+=len(d[k])
                        if k=="text" and d[k].isascii():
                            ascii_text+=1
    elif path.suffix==".json":
        d=json.loads(path.read_text(encoding="utf-8-sig"))
        types={"root":{type(d).__name__}}
        if isinstance(d,dict):
            stats.update(d.keys())
    out={"alias":name,"exists":True,"bytes":size,"sha256":digest.hexdigest(),
         "rows":n,"fields":dict(stats),"types":{k:sorted(v) for k,v in types.items()},
         "roles":{str(k):v for k,v in role.items()},
         "ascii_text_rows":ascii_text,"aggregate_string_field_bytes":dict(text_fields)}
    print(json.dumps(out,ensure_ascii=True,sort_keys=True))
for name,path in FILES.items():
    try:report(name,path)
    except Exception as e:print(json.dumps({"alias":name,"error_type":type(e).__name__}))
