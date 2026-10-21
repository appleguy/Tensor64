#!/bin/zsh
# Mac side. usage: ladder_stage.sh HOST PORT TAG REPO_TAR DATA_DIR
# DATA_DIR holds train_fineweb.bin, val_fineweb.bin, token_manifest.json, expected_data.sha256 (sha256sum format, relative names)
# and tokenizer/ (tokenizer.json, tokenizer_config.json, special_tokens_map.json). Only these approved inputs go to the pod.
set -e
HOST=$1; PORT=$2; TAG=$3; REPO_TAR=$4; D=$5
S="/Volumes/NVM/AI Agent Runtime/state/runpod"; HERE="${0:A:h}"
OPTS=(-i "${RUNPOD_SSH_KEY:-$S/probe_ed25519}" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=25)
ssh $OPTS -p $PORT root@$HOST 'mkdir -p /workspace/probe /workspace/data /workspace/tokenizer /workspace/export /workspace/runs'
scp $OPTS -P $PORT "$REPO_TAR" root@$HOST:/workspace/probe/repo.tar
scp $OPTS -P $PORT "$HERE/ladder_remote_setup.sh" root@$HOST:/workspace/probe/
scp $OPTS -P $PORT "$D/expected_data.sha256" root@$HOST:/workspace/probe/
scp $OPTS -P $PORT "$D/tokenizer/tokenizer.json" "$D/tokenizer/tokenizer_config.json" "$D/tokenizer/special_tokens_map.json" root@$HOST:/workspace/tokenizer/
scp $OPTS -P $PORT "$D/val_fineweb.bin" "$D/token_manifest.json" root@$HOST:/workspace/data/
scp $OPTS -P $PORT "$D/train_fineweb.bin" root@$HOST:/workspace/data/
ssh $OPTS -p $PORT root@$HOST 'bash /workspace/probe/ladder_remote_setup.sh'
echo "STAGE_DONE $TAG $(date -u +%FT%TZ)"
