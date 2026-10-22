#!/bin/bash
# 3B-token pod bundle (owner: "send at least 3B or even more"): export 3B (same view as the 10B export), compare shard prefix with the 10B export, pack to big xz streams (20 shards = 1 GB raw per stream, 1 GiB dict), write prefix manifest for 3B/6B/10B.
D=/Volumes/NVM/Tensor64-Data/g2/out; Q="/Volumes/NVM/AI Coding Projects/Tensor64/experiments/t64_quality"
TOK=/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1
set -e
[ -e $D/pod_slice_v2_3b ] || taskpolicy -b nice -n 15 python3 -u "$Q/export_view_slice_v1.py" --root $D/g2_root_a --view-receipt $D/pod10b_view_train/train_general.view_receipt.json --tokenizer $TOK --output $D/pod_slice_v2_3b --train-tokens 3000000000 --val-tokens 75000000
python3 - <<PY
import hashlib,json,os
D="$D"; out={}
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()
same=0;diff=[]
for i in range(120):
    n=f"train_{i:04d}.bin"
    a,b=D+"/pod_slice_v2_3b/"+n,D+"/pod_slice_v2_10b/"+n
    if os.path.exists(a) and os.path.getsize(a)==os.path.getsize(b) and sha(a)==sha(b): same+=1
    else: diff.append(n)
json.dump({"first120_identical":same,"differ":diff[:10]},open(D+"/pod_prefix_compare.json","w"))
print("prefix compare",same,"of 120 identical",diff[:3])
PY
cd $D && PYTHONUNBUFFERED=1 taskpolicy -b nice -n 15 python3 -u "$Q/pod_pack/pack_slice.py" --group-size 20 --dict-size-mib 1024 $D/pod_slice_v2_3b $D/pod_slice_v2_3b_xz
echo POD3B_PACK_DONE $(date)
