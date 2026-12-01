#!/bin/zsh
set -euo pipefail
cd /Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/glm-maya-l-low-review
export XDG_CONFIG_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/config
export XDG_DATA_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/data
export XDG_CACHE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/cache
export XDG_STATE_HOME=/Volumes/NVM/Paperclip/backends/opencode-glm-flash/state
export OPENCODE_DISABLE_SHARE=1
export OPENCODE_DISABLE_AUTOUPDATE=1
export OPENCODE_DISABLE_DEFAULT_PLUGINS=1
export OPENCODE_DISABLE_EXTERNAL_SKILLS=1
export OPENCODE_MAYA_AUDIT=1
MODEL=native-fleet/wrx80/glm-5.3-flash-maya-l
SESSION=ses_tensor64_senior_glm_20261031_v1
echo "OpenCode native TUI • Tensor64 frozen Argon packet • Maya-L low"
echo "Model: $MODEL • session: $SESSION • source verified"
echo "Paperclip parent: SCO-335 • No paid inference"
exec /Volumes/NVM/AI_Agent_Runtime/opencode/releases/v2.2.2/node_modules/@opencode/cli/bin/opencode.exe --standalone --auto --session "$SESSION" --prompt "$(< GLM_PROMPT.txt)"
