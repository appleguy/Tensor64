#!/bin/sh
# Terminal check for a score reserved with `score_log --begin` (pkg-launch/score_log.md, step 3).
# Run it after the eval ends, however it ended: sbatch --dependency=afterany:JOB --wrap "sh score_check.sh ..."
# Arguments are score_log's common ones. Needs PYTHON, T64_PKG (pkg-launch dir) and MLFLOW_TRACKING_URI.
(cd "${T64_PKG:?}" && "${PYTHON:?}" -B -m training.score_log --check "$@")
rc=$?
[ "$rc" -eq 0 ] && exit 0
printf 'Score missing or incomplete (exit %s, host %s, job %s): score_log --check %s' "$rc" "$(hostname)" "${SLURM_JOB_ID:-none}" "$*" |
    ssh -o BatchMode=yes studio 'PATH=$HOME/.local/bin:$PATH; relay send tensor64-training-infra "$(cat)" --as expect'
exit "$rc"
