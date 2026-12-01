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
SESSION=ses_tensor64_senior_deepseek_v41_max_20261031_v2
echo "Tensor64 frozen review | DeepSeek V4.1 Maya-S | MAX reasoning"
echo "96K context | Engram file-backed on P: | RTX3090 GPU2"
echo "Evidence is read-only | Classification: ADVICE / PHYS HOST SIM ANALYTIC"
exec /Volumes/NVM/AI_Agent_Runtime/opencode/releases/v2.2.2/node_modules/@opencode/cli/bin/opencode.exe --standalone --auto --session "$SESSION" --prompt "$(< DEEPSEEK_PROMPT.txt)"
