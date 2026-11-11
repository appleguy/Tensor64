#!/bin/zsh
# Isolated OpenCode service: never inherit the shared backend's tools or MCPs.
set -eu
D=/Volumes/NVM/Tensor64-Private/working/sabi-sc64-runtime
export HOME="$D/home" XDG_CONFIG_HOME="$D/config" XDG_DATA_HOME="$D/data" XDG_STATE_HOME="$D/state" XDG_CACHE_HOME="$D/cache"
export OPENCODE_CONFIG="$D/opencode.json" OPENCODE_CONFIG_DIR="$D/config" OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=1
export OPENCODE_SERVER_PASSWORD="$(<"$D/password")"
cd "$D"
exec /opt/homebrew/bin/opencode serve --hostname 127.0.0.1 --port 19595
