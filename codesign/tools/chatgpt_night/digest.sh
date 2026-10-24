#!/bin/bash
# Rebuild and publish the overnight ChatGPT digest page. Usage: digest.sh [final]
set -u
P=/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/chatgpt_night_20261024
RUN=/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/chatgpt-night-20261024
ZD=/Volumes/NVM/AI_Agent_Runtime/state/zd
OUT=$RUN/digest.md
LOGJ=$ZD/thread-driver.jsonl
{
echo "title: Tensor64 overnight: ChatGPT Web dispatches (2026-10-24)"
done=$(jq -s '[.[]|select((.file//"")|startswith("night"))|select(.task!=null)]|length' "$LOGJ" 2>/dev/null || echo 0)
echo "summary: 14 ChatGPT Web High threads, one every 30 minutes from 2:00 AM to 8:30 AM PDT, each with follow-up turns. $done finished so far; this page rebuilds as each thread ends. All results are SIM or analysis unless marked MEAS-PHYS; nothing touched the console, WRX80 or any paid service."
echo
echo "Generated $(date '+%Y-%m-%d %H:%M %Z'). Prompts: docs/research_notes/chatgpt_night_20261024/. Results: $ZD/TASK/turn-N.result.md. Repo-work slots leave commits on locked worktrees; nothing is merged or pushed."
echo
[ -f "$RUN/findings.md" ] && { echo "## Findings (synthesis)"; echo; cat "$RUN/findings.md"; echo; }
e14=$(jq -s -c '[.[]|select(.file=="night14_night_synthesis.md")]|last // empty' "$LOGJ" 2>/dev/null)
t14=$(jq -r '.task // empty' <<<"$e14" 2>/dev/null)
if [ -n "$t14" ]; then
  f14=$(ls "$ZD/$t14"/turn-*.result.md 2>/dev/null | tail -1)
  [ -n "$f14" ] && { echo "## Overnight synthesis by ChatGPT (slot 14, not yet reviewed by t64-codesign)"; echo; echo "First 160 lines of $f14:"; echo; head -n 160 "$f14" | sed 's/^## /#### /; s/^# /#### /'; echo; }
fi
echo "## Schedule and status"
echo
echo "| slot | time PDT | class | topic | state |"
echo "|---|---|---|---|---|"
jq -c '.[]' "$P/MANIFEST.json" | while read -r row; do
  slot=$(jq -r .slot <<<"$row"); t=$(jq -r .time <<<"$row"); cls=$(jq -r .cls <<<"$row"); title=$(jq -r .title <<<"$row"); slug=$(jq -r .slug <<<"$row")
  e=$(jq -s -c --arg f "night${slot}_${slug}.md" '[.[]|select(.file==$f)]|last // empty' "$LOGJ" 2>/dev/null)
  if [ -n "$e" ]; then st=$(jq -r '"\(.ended // "ended") \(.status // "-"), \(.turns // 0) turns, \((.elapsed_s // 0)/60|floor) min"' <<<"$e")
  elif [ -d "$RUN/q$slot" ]; then st="running"; else st="scheduled"; fi
  echo "| $slot | $t | $cls | $title | $st |"
done
echo
jq -c '.[]' "$P/MANIFEST.json" | while read -r row; do
  slot=$(jq -r .slot <<<"$row"); title=$(jq -r .title <<<"$row"); slug=$(jq -r .slug <<<"$row"); dec=$(jq -r .decision <<<"$row")
  e=$(jq -s -c --arg f "night${slot}_${slug}.md" '[.[]|select(.file==$f)]|last // empty' "$LOGJ" 2>/dev/null)
  [ -z "$e" ] && continue
  task=$(jq -r '.task // empty' <<<"$e"); [ -z "$task" ] && { echo "## $slot $title"; echo; echo "Not dispatched or failed: $(jq -r '.ended+" "+(.detail//"")' <<<"$e")"; echo; continue; }
  echo "## $slot $title"
  echo
  echo "Decision it informs: $dec"
  echo
  echo "Task $task: $(jq -r '"\(.turns) turns, \((.elapsed_s//0)/60|floor) min, ended \(.ended), status \(.status // "none")"' <<<"$e")."
  echo
  sm=$(jq -r '.summary // empty' "$ZD/$task/result.json" 2>/dev/null)
  [ -n "$sm" ] && { echo "$sm"; echo; }
  ls "$ZD/$task"/turn-*.result.md 2>/dev/null | sed 's/^/- /'
  echo
done
} > "$OUT"
python3 /Volumes/NVM/AI_Coding_Projects/zagent/ops/tools/owner_report.py publish "$OUT" --slug tensor64-night-20261024 >> "$RUN/runner.log" 2>&1
