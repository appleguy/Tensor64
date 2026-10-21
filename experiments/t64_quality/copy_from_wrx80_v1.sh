#!/bin/bash
# WRX80 F:\Tensor64\g2 -> Mac NVM /Volumes/NVM/Tensor64-Data/g2 (owner 2026-10-21: move training data to the Mac NVM). <=200 MB/s (-l 1600000 kbit/s), resumable per directory via DONE markers.
D=/Volumes/NVM/Tensor64-Data/g2
for item in out/g2_root_a out/g2_view_train out/g2_view_val out/g1fix_root out/pod_slice_v1 scratch; do
  name=$(echo $item | tr '/' '_'); [ -f $D/.done_$name ] && continue
  mkdir -p $D/$(dirname $item)
  if scp -r -q -l 1600000 -c aes128-gcm@openssh.com "wrx80:F:/Tensor64/g2/$item" "$D/$(dirname $item)/"; then touch $D/.done_$name; echo "COPIED $item $(date)"; else echo "FAILED $item"; fi
done
mkdir -p $D/out/dedup_g2
for f in dropped.tsv dedup_counts.json pairs_sample.json; do scp -q -l 1600000 "wrx80:F:/Tensor64/g2/out/dedup_g2/$f" $D/out/dedup_g2/ && echo "COPIED dedup_g2/$f"; done
echo COPY_ALL_DONE $(date)
