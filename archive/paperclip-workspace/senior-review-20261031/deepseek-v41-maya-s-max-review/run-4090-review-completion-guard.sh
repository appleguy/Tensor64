#!/bin/zsh
set -u
umask 077
cd "/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/deepseek-v41-maya-s-max-review" || exit 90
echo "WATCH_STARTED_UTC=$(date -u +%FT%TZ)" > REVIEW_4090_GUARD_STARTED.private.txt
while [[ ! -f REVIEW_4090_EXPLICIT_COMPLETE.private.txt ]]; do
  if ! kill -0 47227 2>/dev/null; then
    echo "status=BLOCKED; cause=original_wrapper_disappeared" > REVIEW_4090_GUARD_RESULT.private.txt
    exit 91
  fi
  sleep 5
done
export XDG_CONFIG_HOME="$PWD/config-output-40960"
export XDG_DATA_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/data
export XDG_CACHE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/cache
export XDG_STATE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/state
export OPENCODE_DISABLE_SHARE=1 OPENCODE_DISABLE_AUTOUPDATE=1
export OPENCODE_DISABLE_DEFAULT_PLUGINS=1 OPENCODE_DISABLE_EXTERNAL_SKILLS=1 MAYA_OPEN_DASHBOARD=0
SESSION=ses_tensor64_senior_deepseek_v41_max_20261031_v2
OC=/Volumes/NVM/AI_Agent_Runtime/opencode/releases/v2.2.2/node_modules/@opencode/cli/bin/opencode.exe
if ! "$OC" session export --standalone "$SESSION" > REVIEW_4090_AFTER_8K.private.json 2> REVIEW_4090_GUARD_EXPORT_ERROR.private.log; then
  echo "status=BLOCKED; cause=export_failed" > REVIEW_4090_GUARD_RESULT.private.txt
  exit 92
fi
finish=$(jq -r '[.messages[]|select(.type=="assistant")][-1].finish // "missing"' REVIEW_4090_AFTER_8K.private.json)
if [[ "$finish" == stop ]]; then
  jq -r '[.messages[]|select(.type=="assistant" and .finish=="stop")][-1].content | map(select(.type=="text")|.text) | join("\n")' REVIEW_4090_AFTER_8K.private.json > REVIEW_4090_FIRST_PASS_FINAL.private.txt
  sections=$(grep -Ec '^#{1,4}[[:space:]]+[1-5][.):][[:space:]]+' REVIEW_4090_FIRST_PASS_FINAL.private.txt || true)
  chars=$(wc -c < REVIEW_4090_FIRST_PASS_FINAL.private.txt | tr -d ' ')
  if (( sections >= 5 && chars >= 1000 )); then
    echo "status=FINISHED_FIRST_PASS; finish=stop; sections=$sections; chars=$chars" > REVIEW_4090_GUARD_RESULT.private.txt
    exit 0
  fi
  finish=length
fi
if [[ "$finish" != length && "$finish" != error ]]; then
  echo "status=BLOCKED; cause=unexpected_finish; finish=$finish" > REVIEW_4090_GUARD_RESULT.private.txt
  exit 93
fi
test "$(shasum -a256 EVIDENCE_PACKET_v1.md | awk '{print $1}')" = "4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6" || exit 94
test "$(jq -r '.provider["native-fleet"].models["wrx80/deepseek-v4.1-flash-maya-s-4090"].limit.output' "$XDG_CONFIG_HOME/opencode/opencode.json")" = 40960 || exit 95
running=$(curl -fsS --max-time 8 http://127.0.0.1:19355/running 2>/dev/null | jq -r '.running | if length == 1 and .[0].model == "deepseek-v4.1-flash-maya-s-4090" and .[0].state == "ready" then "ok" else "not-ready" end')
if [[ "$running" != ok ]]; then
  echo "status=BLOCKED; cause=4090_route_not_ready; finish=$finish" > REVIEW_4090_GUARD_RESULT.private.txt
  exit 96
fi
echo "status=CONTINUING_40K; prior_finish=$finish; started=$(date -u +%FT%TZ)" > REVIEW_4090_GUARD_RESULT.private.txt
PROMPT='Finish the original frozen Tensor64 senior architecture review in this existing session. The previous reply hit the output ceiling before completing. Deliver a complete standalone five-section final analysis, overall ADVICE, distinguish PHYS HOST SIM ANALYTIC evidence from ADVICE, and provide source pointers and bounded falsifiable experiments. The frozen EVIDENCE_PACKET_v1.md is the only evidence. No unrelated files, edits, publication, dispatch or browsing. Complete the final answer in this turn.'
"$OC" run --standalone --auto --session "$SESSION" --model 'native-fleet/wrx80/deepseek-v4.1-flash-maya-s-4090#max' --format json "$PROMPT" > REVIEW_4090_40K_OUTPUT.private.jsonl 2> REVIEW_4090_40K_STDERR.private.log
rc=$?
printf "status=CONTINUATION_EXITED; exit=%s; finished=%s\n" "$rc" "$(date -u +%FT%TZ)" > REVIEW_4090_GUARD_RESULT.private.txt
"$OC" session export --standalone "$SESSION" > REVIEW_4090_FINAL_SESSION.private.json 2> REVIEW_4090_FINAL_EXPORT_ERROR.private.log || true
exit "$rc"
