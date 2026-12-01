#!/bin/zsh
set -u
umask 077
cd /Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/deepseek-v41-maya-s-max-review || exit 90
if [[ -e REVIEW_4090_RESUME_COMPLETE.private.txt ]]; then
  echo "Existing result marker; refusing duplicate" >&2
  exit 91
fi
printf "STARTED_UTC=%s\n" "$(date -u +%FT%TZ)" > REVIEW_4090_RESUME_STARTED.private.txt
zsh ./launch-opencode-4090-resume.sh > REVIEW_4090_RESUME_OUTPUT.private.log 2>&1
rc=$?
printf "EXIT_CODE=%s\nFINISHED_UTC=%s\n" "$rc" "$(date -u +%FT%TZ)" > REVIEW_4090_RESUME_COMPLETE.private.txt
exit "$rc"
