#!/bin/zsh
set -u
umask 077
cd /Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/deepseek-v41-maya-s-max-review || exit 90
export XDG_CONFIG_HOME="$PWD/config"
export XDG_DATA_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/data
export XDG_CACHE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/cache
export XDG_STATE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/state
export OPENCODE_DISABLE_SHARE=1 OPENCODE_DISABLE_AUTOUPDATE=1
export OPENCODE_DISABLE_DEFAULT_PLUGINS=1 OPENCODE_DISABLE_EXTERNAL_SKILLS=1
export MAYA_OPEN_DASHBOARD=0
test "$(shasum -a256 EVIDENCE_PACKET_v1.md | awk '{print $1}')" = "4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6" || exit 92
test ! -e REVIEW_4090_EXPLICIT_COMPLETE.private.txt || exit 93
printf "STARTED_UTC=%s\n" "$(date -u +%FT%TZ)" > REVIEW_4090_EXPLICIT_STARTED.private.txt
PROMPT='Resume the interrupted independent Tensor64 review, using ONLY the already pinned EVIDENCE_PACKET_v1.md and this previous session. Produce a complete standalone ADVICE review with the original five requested sections, clearly tagging PHYS HOST SIM ANALYTIC versus ADVICE. No other source reads, edits, publication, provider calls, or dispatch. Finish normally, using Max reasoning.'
/Volumes/NVM/AI_Agent_Runtime/opencode/releases/v2.2.2/node_modules/@opencode/cli/bin/opencode.exe run --standalone --auto --session ses_tensor64_senior_deepseek_v41_max_20261031_v2 --model 'native-fleet/wrx80/deepseek-v4.1-flash-maya-s-4090#max' --format json "$PROMPT" > REVIEW_4090_EXPLICIT_OUTPUT.private.jsonl 2> REVIEW_4090_EXPLICIT_STDERR.private.log
rc=$?
printf "EXIT_CODE=%s\nFINISHED_UTC=%s\n" "$rc" "$(date -u +%FT%TZ)" > REVIEW_4090_EXPLICIT_COMPLETE.private.txt
exit "$rc"
