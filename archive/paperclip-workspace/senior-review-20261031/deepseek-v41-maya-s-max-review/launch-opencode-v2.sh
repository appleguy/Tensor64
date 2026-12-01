#!/bin/zsh
set -euo pipefail
cd /Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/deepseek-v41-maya-s-max-review
export XDG_CONFIG_HOME="$PWD/config"
export XDG_DATA_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/data
export XDG_CACHE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/cache
export XDG_STATE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/state
export OPENCODE_DISABLE_SHARE=1
export OPENCODE_DISABLE_AUTOUPDATE=1
export OPENCODE_DISABLE_DEFAULT_PLUGINS=1
export OPENCODE_DISABLE_EXTERNAL_SKILLS=1
export MAYA_OPEN_DASHBOARD=0
test "$(shasum -a256 EVIDENCE_PACKET_v1.md | awk '{print $1}')" = 4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6
SESSION=ses_tensor64_senior_deepseek_v41_max_20261031_v2
echo "DeepSeek V4.1 Maya-S | MAX reasoning | 96K"
echo "GPU2 on WRX, DSpark MTP capped at 2, Engram on P: disk"
echo "Frozen Tensor64 packet verified SHA256; classify overall ADVICE"
exec /Volumes/NVM/AI_Agent_Runtime/opencode/releases/v2.2.2/node_modules/@opencode/cli/bin/opencode.exe --standalone --auto --session "$SESSION" --prompt "$(< DEEPSEEK_PROMPT.txt)"
