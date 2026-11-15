#!/bin/bash
# WRX80 b-vi34-sqresume/cg_run_b.sh (batched, length-trimmed cond-gap scorer), with the hard-coded export, sets and paths as arguments.
# usage: cg_run_b.sh OUT CKPT EXPORT HELDOUT TRAIN   env: PY CODE_SFT SQ TOK THREADS (from the host profile)
set -euo pipefail
export CUDA_VISIBLE_DEVICES= PYTHONPATH=$CODE_SFT PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${THREADS:-10}
cd "$SQ"
exec "$PY" cond_gap_nll_b.py --ckpt "$2" --export "$3" --tokenizer "$TOK" --heldout "$4" --train "$5" --out "$1" --threads "${THREADS:-10}" --batch 24
