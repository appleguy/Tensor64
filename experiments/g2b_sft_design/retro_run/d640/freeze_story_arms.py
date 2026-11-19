#!/usr/bin/env python3
"""Freeze a 1M-label SimpleStories arm and matched instruction-record control."""
import hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from tokenizers import Tokenizer
from templates import chat

SAMPLE, RECORDS, TOKENIZER, OUT = map(Path, sys.argv[2:6])
TARGET = 1_000_000
SEED = "D640-clean-story-v1-20261118"
tok = Tokenizer.from_file(str(TOKENIZER)); tok.encode_special_tokens = True

def read(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

pool = [r for r in read(SAMPLE) if isinstance(r.get("text"), str)]
random.Random(SEED).shuffle(pool)

# Tokenize the actual retained current-recipe instruction records, preserving their turns.
control_pools=defaultdict(list)
for r in read(RECORDS):
    if r.get("accepted_for_training") is not True or r.get("completion_finished") is not True: continue
    turns=r.get("turns")
    if not turns or turns[-1][0]!="assistant": continue
    try: ids, labels=chat(tok, [tuple(t) for t in turns], max_tokens=512)
    except (ValueError, TypeError): continue
    n=sum(x>=0 for x in labels)
    if not 50<=n<=512: continue
    b=n//64*64
    control_pools[b].append({"id":r["record_id"],"source":"current-recipe","edition":"retained-LR3e-5-instruction-records","license":"internal training record; provenance inherited; not redistributed","license_locator":"/srv/wNVM/datasets/tensor64/t64-d640-posttrain-run-s1997-ce-lr3e5/data/records.jsonl; source-family field retained","source_record_id":r["record_id"],"synthetic":False,"source_family":r.get("source_family"),"turns":turns,"supervised_tokens":n,"bucket":b})

# Respect the per-bucket 10% ceiling while selecting as close to 1M labels as possible.
caps={b:int(len(rows)/.9) for b,rows in control_pools.items()}
story=[]; total=0; used=Counter()
for r in pool:
    n=int(r["supervised_tokens"]); b=n//64*64
    if used[b] < caps.get(b,0) and total+n <= TARGET:
        story.append({"id":r["id"],"source":r["source"],"edition":r["edition"],"license":r["license"],"license_locator":r["license_locator"],"source_record_id":r["source_record_id"],"synthetic":True,"text":r["text"],"supervised_tokens":n,"bucket":b})
        used[b]+=1; total+=n
    if total >= TARGET-512: break
if not story or total<TARGET*.99: raise SystemExit(f"story underfilled under bucket caps: {total}; caps={caps}; counts={dict(used)}")
target_hist=Counter(r["bucket"] for r in story)

control=[]; shortages={}
for b,n in sorted(target_hist.items()):
    candidates=control_pools[b]
    max_n=int(len(candidates)/.9)
    control_n=min(n,len(candidates))
    if control_n < n*.9: shortages[b]=n-control_n; continue
    # Select a deterministic window centered on story-arm label sum in this bucket.
    goal=sum(x["supervised_tokens"] for x in story if x["bucket"]==b)
    candidates.sort(key=lambda x:(x["supervised_tokens"],x["id"]))
    # Sliding n-record window minimizes absolute token-total error.
    sums=[sum(x["supervised_tokens"] for x in candidates[i:i+control_n]) for i in range(len(candidates)-control_n+1)]
    best=min(range(len(sums)),key=lambda i:(abs(sums[i]-goal),hashlib.sha256((SEED+str(b)+str(i)).encode()).hexdigest()))
    control.extend(candidates[best:best+control_n])
if shortages: raise SystemExit(f"control bucket shortages: {shortages}")

def dump(name, rows):
    p=OUT/name
    with p.open("w",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n")
    return p
def summary(rows):
    return {"records":len(rows),"supervised_tokens":sum(r["supervised_tokens"] for r in rows),"histogram":dict(sorted(Counter(r["bucket"] for r in rows).items()))}
OUT.mkdir(parents=True,exist_ok=True)
sp=dump("story-arm-v1.jsonl",story); cp=dump("control-arm-v1.jsonl",control)
s,c=summary(story),summary(control)
delta=abs(s["supervised_tokens"]-c["supervised_tokens"])/s["supervised_tokens"]
bucket_delta={str(b):abs(s["histogram"].get(b,0)-c["histogram"].get(b,0))/max(1,s["histogram"].get(b,0)) for b in set(s["histogram"])|set(c["histogram"])}
if delta>.01 or max(bucket_delta.values(),default=0)>.10: raise SystemExit(f"match failed labels={delta:.4%}, buckets={bucket_delta}")
report={"seed":SEED,"target_tokens":TARGET,"story":s,"control":c,"label_delta_fraction":delta,"bucket_count_delta_fraction":bucket_delta,"tokenizer_path":str(TOKENIZER),"tokenizer_sha256_expected":"27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611","context_tokens":512,"pd_training_rows":0}
(OUT/"arm-summary.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
print(json.dumps(report,sort_keys=True))
