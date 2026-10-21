#!/bin/zsh
# Mac side. usage: ladder_wait.sh PODS_TSV DEADLINE_MIN   (PODS_TSV lines: TAG HOST PORT). Exits when every pod has
# /workspace/export/ALL_DONE, or at the deadline, then prints each pod's arm summaries.
S="/Volumes/NVM/AI Agent Runtime/state/runpod"
OPTS=(-i "${RUNPOD_SSH_KEY:-$S/probe_ed25519}" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20)
end=$(( $(date +%s) + $2 * 60 )); typeset -A done_
while [ $(date +%s) -lt $end ]; do
  all=1
  while read -r tag host port; do
    [ -z "$tag" ] && continue
    [ "${done_[$tag]}" = 1 ] && continue
    if ssh $OPTS -p $port root@$host 'test -f /workspace/export/ALL_DONE' 2>/dev/null; then done_[$tag]=1; else all=0; fi
  done < "$1"
  [ $all = 1 ] && break
  sleep 30
done
echo "WAIT_END $(date) done=${(kv)done_}"
while read -r tag host port; do
  [ -z "$tag" ] && continue
  ssh $OPTS -p $port root@$host 'cat /workspace/export/*/arm_summary.json 2>/dev/null; tail -n 2 /workspace/runs/*/stdout.log 2>/dev/null' 2>&1 | sed "s/^/$tag /"
done < "$1"
