#!/usr/bin/env bash
# Mac-side launcher for run_d640.sh on WRX80 GPU2 under the fleet lease (b-n3yp.4). Holds wrx80/gpu/2 for tensor64-lead at
# priority 1 for exactly as long as the remote run lives: a Sabi (prio 0) holder is preempted after the grace (it is mailed and
# the WRX80 gpu-stop adapter stops it), the lease is renewed every 10m (TTL 30m, fail-closed if this Mac process dies), and it is
# released when the run exits. Cancelling the lease (supervisor lease cancel ID BY REASON) stops the run. Resumable: rerun.
# usage: launch_d640.sh [run_d640.sh args]   env: T64_LEASE_GRACE (10m) T64_LEASE_WAIT (30m) T64_PURPOSE T64_SUPERVISOR_BIN
set -euo pipefail
HOST=wrx80
DIR=/srv/wrx-windows/T/Tensor64/b-913l8-retro
RES=wrx80/gpu/2
SUP=${T64_SUPERVISOR_BIN:-$HOME/.local/bin/supervisor}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=60 "$HOST")

if [[ ${1:-} == --remote ]]; then  # runs under `supervisor lease run`: start detached on WRX80, wait for it to exit
  shift
  pid=$("${SSH[@]}" "cd $DIR && setsid nohup bash run_d640.sh$(printf ' %q' "$@") >>run_d640.log 2>&1 </dev/null & echo \$!")
  [[ $pid =~ ^[0-9]+$ ]] || { echo "launch_d640: remote start failed: $pid" >&2; exit 1; }
  echo "launch_d640: run_d640.sh pid $pid on $HOST (log $DIR/run_d640.log)"
  trap '"${SSH[@]}" "kill -TERM -- -$pid" 2>/dev/null || :; exit 143' TERM INT HUP
  while :; do  # an ssh failure is not an exit: only a reachable host with the pid gone ends the hold
    if out=$("${SSH[@]}" "kill -0 $pid 2>/dev/null && echo alive || echo gone" 2>/dev/null) && [[ $out == gone ]]; then
      exit 0
    fi
    sleep 60 & wait $!
  done
fi

held=$("$SUP" lease list -json | jq -r --arg r "$RES" '.[]? | select(.resource == $r and (.state == "active" or .state == "lapsed")) | "\(.holder) \(.id)"')
if [[ $held == tensor64-lead* ]]; then  # a priority acquire would preempt (gpu-stop) our own live run
  echo "launch_d640: $RES already leased to ${held}; let that run finish or release it first" >&2
  exit 3
fi
exec "$SUP" lease run -priority 1 -preempt -grace "${T64_LEASE_GRACE:-10m}" -ttl 30m -wait "${T64_LEASE_WAIT:-30m}" \
  -notify tensor64-lead -purpose "${T64_PURPOSE:-Tensor64 D640 retro run (launch_d640.sh)}" \
  "$RES" tensor64-lead -- "$0" --remote "$@"
