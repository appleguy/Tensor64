#!/bin/bash
# Mac Pro: copy every ckpt_step_*.pt of the D640 run from WRX80 wNVM (RAID0, never a sole copy) to NVM, sha256-checked.
# usage: archive_ckpts.sh [STEP]    STEP: block until ckpt_step_STEP.pt exists first (e.g. 1908 = 250M). Idempotent.
# env: SRC (wrx80:/srv/wNVM/AI_Agent_Runtime/t64-d640-run)  DEST (/Volumes/NVM/Tensor64-Private/results/b-913l8-retro/d640-ckpts)
set -euo pipefail
SRC=${SRC:-wrx80:/srv/wNVM/AI_Agent_Runtime/t64-d640-run} DEST=${DEST:-/Volumes/NVM/Tensor64-Private/results/b-913l8-retro/d640-ckpts}
H=${SRC%%:*} DIR=${SRC#*:}
mkdir -p "$DEST"
# ckpt_step files are written whole then renamed; wait for the name, then 60 s of unchanged size
[ -z "${1:-}" ] || ssh -o BatchMode=yes "$H" "f=$DIR/ckpt_step_$1.pt; until [ -f \$f ]; do sleep 60; done; \
  s=0; until [ \$(stat -c %s \$f) = \$s ]; do s=\$(stat -c %s \$f); sleep 60; done"
ssh -o BatchMode=yes "$H" "cd $DIR && sha256sum ckpt_step_*.pt 2>/dev/null" | while read -r sum name; do
  [ -f "$DEST/$name" ] && continue
  scp -q "$H:$DIR/$name" "$DEST/$name.part"
  [ "$(shasum -a 256 "$DEST/$name.part" | cut -d' ' -f1)" = "$sum" ] || { echo "sha mismatch $name"; exit 1; }
  mv "$DEST/$name.part" "$DEST/$name"; echo "$sum  $name" >> "$DEST/SHA256SUMS"; echo "archived $name ${sum:0:8}"
done
