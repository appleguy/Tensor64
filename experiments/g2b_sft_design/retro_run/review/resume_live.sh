#!/bin/bash
# WRX80: relaunch the live retro run from its own latest.pt (same run_retro.sh, same args), adding --pause-file for graceful reviews.
# Called by review_checkpoint.sh as AFTER_COOLDOWN, or by hand: ssh wrx80 bash -s < resume_live.sh
set -euo pipefail
T=/srv/wrx-windows/T/Tensor64/b-913l8-retro; SAVE=/srv/wNVM/datasets/tensor64/from-E-20261116/b-913l8-retro-run  # moved off E: 2026-11-16 (MOVED_20261116.md)
! pgrep -f "train_t64cs_retro.py --data-dir $T/mix --save-dir $SAVE" >/dev/null || { echo "live run already running"; exit 1; }
[ ! -e $SAVE/PAUSE ] || mv $SAVE/PAUSE $SAVE/PAUSE.used-$(date -u +%Y%m%dT%H%M%SZ)
[ ! -e $SAVE/PAUSED ] || mv $SAVE/PAUSED $SAVE/PAUSED.used-$(date -u +%Y%m%dT%H%M%SZ)
cd $T && (nohup ./run_retro.sh --pause-file $SAVE/PAUSE >> run_retro.log 2>&1 < /dev/null &)
sleep 5; pgrep -af "save-dir $SAVE" | cut -c1-120
