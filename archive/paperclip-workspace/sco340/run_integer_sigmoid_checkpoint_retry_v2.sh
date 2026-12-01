#!/bin/sh
cd /Volumes/NVM/Paperclip/workspaces/tensor64/sco340 || exit 1
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python -u audit_integer_sigmoid_checkpoint_retry_v2.py > integer_sigmoid_checkpoint_retry_v2.stdout 2> integer_sigmoid_checkpoint_retry_v2.stderr
status=$?
printf '%s\n' "$status" > integer_sigmoid_checkpoint_retry_v2.exit
exit "$status"
