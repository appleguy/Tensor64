#!/bin/bash
# Exit when: a non-Lead comment appears on SCO-201 or SCO-127 after $1, or the seat rollout grows, or $2 seconds pass. Read-only.
SINCE="$1"; MAXS="$2"; L=/Volumes/NVM/Paperclip/workspaces/tensor64/sco127/seat/rollout-full-20261030T0059Z.jsonl
LEAD=bddd515a-8353-4133-bd35-017c22b334f3
base=$(ssh -o BatchMode=yes -o ConnectTimeout=8 m2-macbook-pro.local 'stat -f %z /Users/scott/.codex/sessions/2026/10/27/rollout-2026-10-27T19-38-37-01a1805f-b109-7750-a8dd-995b29f7a6b2.jsonl')
end=$((SECONDS+MAXS))
while [ $SECONDS -lt $end ]; do
  for iss in SCO-201 SCO-127; do
    n=$(api GET /api/issues/$iss/comments "[.[]|select(.createdAt>\"$SINCE\" and .authorAgentId!=\"$LEAD\")]|length" 2>/dev/null)
    if [ "${n:-0}" -gt 0 ]; then echo "NEW_COMMENT $iss count=$n at $(date -u +%FT%TZ)"; exit 0; fi
  done
  cur=$(ssh -o BatchMode=yes -o ConnectTimeout=8 m2-macbook-pro.local 'stat -f %z /Users/scott/.codex/sessions/2026/10/27/rollout-2026-10-27T19-38-37-01a1805f-b109-7750-a8dd-995b29f7a6b2.jsonl' 2>/dev/null)
  if [ -n "$cur" ] && [ "$cur" != "$base" ]; then echo "SEAT_ACTIVITY size $base -> $cur at $(date -u +%FT%TZ)"; exit 0; fi
  sleep 15
done
echo "TIMEOUT at $(date -u +%FT%TZ)"
