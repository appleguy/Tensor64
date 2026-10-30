#!/bin/bash
# Metadata only: names, sizes and mtimes of Codex rollouts touched in the last 3 hours. No content.
now=$(date +%s)
echo "now $(date -u +%FT%TZ)"
find /Users/scott/.codex/sessions -name 'rollout-*.jsonl' -mmin -180 -exec stat -f '%m %z %N' {} \; 2>/dev/null | sort -rn | head -15 | while read m z n; do
  printf '%s age=%ss size=%s %s\n' "$(date -u -r $m +%FT%TZ)" "$((now-m))" "$z" "${n##*/}"
done
echo "== seat rollout"
ls -l /Users/scott/.codex/sessions/2026/10/27/rollout-2026-10-27T19-38-37-01a1805f-*.jsonl 2>&1
echo "== chrome ext host / plugin dir (names only)"
ls -la /Users/scott/.codex/plugins/cache/openai-bundled/chrome/latest/ 2>&1 | head -20
ls -la /Users/scott/.codex/plugins/cache/openai-bundled/chrome/latest/extension-host/macos/arm64/ 2>&1 | head
echo "== candidate logs (names, mtimes)"
find /Users/scott/Library/Logs /Users/scott/.codex/log /Users/scott/.codex/logs /Users/scott/Library/Application\ Support/Codex -maxdepth 3 \( -iname '*chrome*' -o -iname '*computer*' -o -iname '*browser*' -o -iname '*extension*' \) -mmin -600 -type f 2>/dev/null | head -20
