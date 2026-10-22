#!/bin/bash
# Pack the FULL 10B export into 1 GB-raw xz streams (20 shards = 500M tokens per stream, 1 GiB dict): any prefix study downloads the first N streams (3B = 6 streams); no separate 3B export (a separately exported 3B differs byte-wise from the 10B's first 120 shards).
D=/Volumes/NVM/Tensor64-Data/g2/out; Q="/Volumes/NVM/AI Coding Projects/Tensor64/experiments/t64_quality"
cd $D && PYTHONUNBUFFERED=1 taskpolicy -b nice -n 15 python3 -u "$Q/pod_pack/pack_slice.py" --group-size 20 --dict-size-mib 1024 $D/pod_slice_v2_10b $D/pod_slice_v2_10b_xz
echo POD10B_PACK_DONE $(date)
