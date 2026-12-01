#!/bin/sh
# Restores pre-restack fields for SCO-335 restack mutations (2026-10-31).
# Usage: ROLLBACK.sh /path/to/pcapi-equivalent   (an authenticated "METHOD PATH [JSON]" helper)
# Created issues (SCO-339/340/341) are cancelled, not deleted. Comments are not removed.
set -eu
A=${1:?authenticated api helper}; M=$(dirname "$0")/mutations
for f in "$M"/SCO-*.before.json; do
  id=$(basename "$f" .before.json)
  body=$(jq -c '{status,priority,description,assigneeAgentId,assigneeUserId,blockedByIssueIds:[.blockedBy[]?.id]}' "$f")
  echo "restore $id"; "$A" PATCH "/api/issues/$id" "$body" | jq -c '{identifier,status,priority}'
done
for id in SCO-339 SCO-340 SCO-341; do "$A" PATCH "/api/issues/$id" '{"status":"cancelled"}' | jq -c '{identifier,status}'; done
