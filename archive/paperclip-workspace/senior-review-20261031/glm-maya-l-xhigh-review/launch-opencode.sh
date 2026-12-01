#!/bin/zsh
set -euo pipefail
cd /Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/glm-maya-l-xhigh-review
export XDG_CONFIG_HOME="$PWD/config"
export XDG_DATA_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/data
export XDG_CACHE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/cache
export XDG_STATE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/state
export OPENCODE_DISABLE_SHARE=1
export OPENCODE_DISABLE_AUTOUPDATE=1
export OPENCODE_DISABLE_DEFAULT_PLUGINS=1
export OPENCODE_DISABLE_EXTERNAL_SKILLS=1
MODEL=native-fleet/wrx80/glm-5.3-flash-maya-l#xhigh
SESSION=ses_tensor64_senior_glm_xhigh_20261031_v1
echo "OpenCode native TUI: Maya-L xhigh / WRX80 GPU2"
echo "Session: $SESSION; frozen review packet; 96K context"
echo "xhigh maps to Maya maximum reasoning; fixed MTP draft 2"
exec /Volumes/NVM/AI_Agent_Runtime/opencode/releases/v2.2.2/node_modules/@opencode/cli/bin/opencode.exe --standalone --auto --session "$SESSION" --prompt "$(< GLM_PROMPT.txt)"
