#!/bin/bash
set -euo pipefail
r=/Volumes/NVM/AI_Agent_Runtime/tmp/t-qa-panel
b=/Volumes/NVM/Tensor64-Private/working/qa-pilot/panel-v1
exec "$r/qa-panel-freeze-v7" "$@" --extra-requests "$b/extra-v7/requests.jsonl" --extra-author-root "$b/sabi-w680-extra-v7" --allow-shortfall
