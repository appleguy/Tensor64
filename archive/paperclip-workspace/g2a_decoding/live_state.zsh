#!/bin/zsh -f
set -eu
paperclip_base="${PAPERCLIP_API_URL%/}"
paperclip_base="${paperclip_base%/api}"
curl --silent --show-error --fail-with-body --max-time 30 \
  -H "Authorization: Bearer $PAPERCLIP_API_KEY" \
  --output /Volumes/NVM/Paperclip/workspaces/tensor64/g2a_decoding/live-issue-state.json \
  "$paperclip_base/api/issues/$PAPERCLIP_TASK_ID"
jq '{identifier,title,status,assigneeAgentId,monitorNextCheckAt,executionPolicy,updatedAt}' \
  /Volumes/NVM/Paperclip/workspaces/tensor64/g2a_decoding/live-issue-state.json
