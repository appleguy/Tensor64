#!/bin/bash
# deduped G2 text (WRX80 F:\Tensor64\g2\out\dedup_g2\*.jsonl, 172 GB) -> Mac Vault, so the deduped TEXT survives deletion of the WRX80 copy (retokenize later)
D=/Volumes/NVM/Tensor64-Private/working/t64-corpus/g2_dedup_text
for f in $(ssh wrx80 'dir /b F:\Tensor64\g2\out\dedup_g2\*.jsonl' | tr -d '\r'); do
  [ -f $D/.ok_$f ] && continue
  if scp -q -l 1600000 -c aes128-gcm@openssh.com "wrx80:F:/Tensor64/g2/out/dedup_g2/$f" $D/$f; then touch $D/.ok_$f; else echo "FAILED $f"; fi
done
echo TEXT_COPY_DONE $(date)
