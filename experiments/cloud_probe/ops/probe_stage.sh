#!/bin/zsh
# usage: stage.sh HOST PORT TAG
set -e
HOST=$1; PORT=$2; TAG=$3
S="/Volumes/NVM/AI Agent Runtime/state/runpod"; R="/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/r30/probe"; C="/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_probe"
OPTS=(-i "$S/probe_ed25519" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$S/known_hosts" -o ConnectTimeout=25)
ssh $OPTS -p $PORT root@$HOST 'mkdir -p /workspace/probe/repo /workspace/probe/tokens /workspace/probe/tokenizer /workspace/probe/results /workspace/probe/logs'
scp $OPTS -P $PORT "$R/repo.tar" "$R/expected.sha256" "$R/remote_setup.sh" root@$HOST:/workspace/probe/
scp $OPTS -P $PORT "$C/tokens/train_fineweb.bin" "$C/tokens/val_fineweb.bin" "$C/tokens/token_manifest.json" root@$HOST:/workspace/probe/tokens/
scp $OPTS -P $PORT "$C/tokenizer_frozen8k/tokenizer.json" "$C/tokenizer_frozen8k/tokenizer_config.json" "$C/tokenizer_frozen8k/special_tokens_map.json" root@$HOST:/workspace/probe/tokenizer/
ssh $OPTS -p $PORT root@$HOST 'bash /workspace/probe/remote_setup.sh'
echo "STAGE_DONE $TAG"
