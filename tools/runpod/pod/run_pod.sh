#!/bin/bash
# On-pod entry for one 400M-token run. Called by the Studio driver:
#   bash /workspace/t64/code/run_pod.sh <run-dir> <arm> <schedule> <fade-start> <fade-end> <watchdog-seconds>
# Self-timeout: the watchdog kills the trainer and then the container, so a lost
# driver cannot leave a GPU billing.
set -uo pipefail
RUN=${1:-/workspace/t64/run}
ARM=${2:-d512e10}
SCHEDULE=${3:-fade}
FADE_START=${4:-0.2}
FADE_END=${5:-0.6}
WATCHDOG=${6:-14400}
ROOT=/workspace/t64
CODE=$ROOT/code
DATA=$ROOT/data
mkdir -p "$RUN"

{
  echo "host=$(hostname)"
  echo "egress_ip=$(curl -s -m 10 ifconfig.me || true)"
  nvidia-smi -L
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,compute_mode --format=csv,noheader
  python3 -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)" 2>&1
  python3 -c "import triton; print('triton', triton.__version__)" 2>&1
  df -h /workspace | tail -1
} > "$RUN/pod_info.txt" 2>&1

# watchdog: kill the trainer at the deadline, then exit the container
nohup bash -c "sleep $WATCHDOG; echo '{\"event\":\"watchdog_kill\",\"ts\":\"'\$(date -Is)'\"}' >> $RUN/watchdog.jsonl; pkill -f train_c2k_canonical; sleep 60; kill 1" \
  > /dev/null 2>&1 &
echo "watchdog ${WATCHDOG}s started"

cd "$CODE" || exit 1
export PYTHONPATH=$CODE
export OMP_NUM_THREADS=8
export TORCHINDUCTOR_CACHE_DIR=$ROOT/inductor-cache

# the image ships torch but no numpy (PEP 668 env: --break-system-packages)
python3 -c "import numpy" 2>/dev/null || pip install --no-cache-dir -q --break-system-packages numpy

# fail fast on the schedule patch before spending GPU minutes
if ! python3 tests/test_fade_in.py > "$RUN/unit.log" 2>&1; then
  echo "UNIT TEST FAILED" | tee -a "$RUN/unit.log"
  exit 3
fi
echo "unit ok" >> "$RUN/unit.log"

python3 -u -m scripts.train_c2k_canonical \
  --arch-json "arms/${ARM}.json" \
  --mix-json "$DATA/mix-pod.json" \
  --val-bin "$DATA/val-all.bin" \
  --out-dir "$RUN" \
  --batch 16 --accum 4 --ctx 512 \
  --tokens 400000000 \
  --eval-every 100000000 \
  --save-every-tokens 100000000 \
  --ckpt-every-tokens 100000000 \
  --log-every 50 \
  --compile --compile-mode default \
  --schedule "$SCHEDULE" --fade-start "$FADE_START" --fade-end "$FADE_END" \
  > "$RUN/train.log" 2>&1
rc=$?
echo "$rc" > "$RUN/exit_code"
date -Is >> "$RUN/exit_code"
if [ "$rc" -ne 0 ]; then
  tail -60 "$RUN/train.log" > "$RUN/tail.txt"
fi
echo "trainer exit $rc"
exit "$rc"
