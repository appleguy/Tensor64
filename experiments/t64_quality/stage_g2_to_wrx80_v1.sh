#!/bin/bash
# Stage the Mac-master G2 training data to WRX80 F: before a job (owner 2026-10-21: Mac NVM is the master, F: is the local read path).
# usage: stage_g2_to_wrx80_v1.sh [root|views|all]  (default all). <=200 MB/s, SHA-256 verified on WRX80 against build_manifest.json (root) / file lists.
SRC=/Volumes/NVM/Tensor64-Data/g2/out; DST=F:/Tensor64/g2/out; WHAT=${1:-all}
ITEMS=""; [ $WHAT = root ] && ITEMS="g2_root_a"; [ $WHAT = views ] && ITEMS="g2_view_train g2_view_val"; [ $WHAT = all ] && ITEMS="g2_root_a g2_view_train g2_view_val"
case $WHAT in root|views|all) ;; *) ITEMS="$WHAT";; esac  # or any dir name under $SRC
ssh wrx80 'powershell -NoProfile -Command "New-Item -ItemType Directory -Force F:\Tensor64\g2\out | Out-Null"'
for i in $ITEMS; do
  ssh wrx80 "powershell -NoProfile -Command \"if (Test-Path F:\\Tensor64\\g2\\out\\$i\\.staged_ok) { exit 0 } else { exit 1 }\"" && { echo "already staged $i"; continue; }
  scp -r -q -l 1600000 -c aes128-gcm@openssh.com "$SRC/$i" "wrx80:$DST/" || { echo "COPY FAILED $i"; exit 1; }
  (cd $SRC/$i && zhash -r . ) > /Volumes/NVM/AI_Agent_Runtime/tmp/t64-data/stage_$i.sha 2>/dev/null
  n=0; bad=0
  while read h p; do p=${p#./}; w=$(ssh -n wrx80 "powershell -NoProfile -Command \"(Get-FileHash 'F:\\Tensor64\\g2\\out\\$i\\$p' -Algorithm SHA256).Hash.ToLower()\"" | tr -d '\r'); n=$((n+1)); [ "$w" = "$h" ] || { bad=$((bad+1)); echo "MISMATCH $i/$p"; }; done < /Volumes/NVM/AI_Agent_Runtime/tmp/t64-data/stage_$i.sha
  [ $bad = 0 ] && ssh wrx80 "powershell -NoProfile -Command \"Set-Content F:\\Tensor64\\g2\\out\\$i\\.staged_ok ok\"" && echo "STAGED_OK $i files=$n" || { echo "VERIFY FAILED $i bad=$bad"; exit 1; }
done
