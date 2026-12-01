#!/bin/zsh -f
set -eu
paperclip_base="${PAPERCLIP_API_URL%/}"
paperclip_base="${paperclip_base%/api}"
here=/Volumes/NVM/Paperclip/workspaces/tensor64/g2a_decoding
http_code=$(curl --silent --show-error --max-time 30 -X PATCH \
  -H "Authorization: Bearer $PAPERCLIP_API_KEY" \
  -H "X-Paperclip-Run-Id: $PAPERCLIP_RUN_ID" \
  -H 'Content-Type: application/json' \
  --data-binary "@$here/completion-payload.json" \
  --output "$here/completion-response.json" --write-out '%{http_code}' \
  "$paperclip_base/api/issues/$PAPERCLIP_TASK_ID")
if [[ "$http_code" != 2* ]]; then
  printf 'Completion write rejected: HTTP %s\n' "$http_code" >&2
  jq '{error,details}' "$here/completion-response.json" >&2
  exit 1
fi
jq -e '.identifier == "SCO-868" and .status == "done" and .monitorNextCheckAt == null and .executionPolicy.monitor == null' "$here/completion-response.json" >/dev/null
jq '{identifier,title,status,monitorNextCheckAt,commentSaved:(.comment != null)}' "$here/completion-response.json"
