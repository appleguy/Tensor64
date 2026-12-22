#!/bin/bash
# run_console.sh ROM OUTDIR [ROM OUTDIR ...]   boot each ROM on the SC64 (soft reset when the running ROM has sc64aux, else smart-plug power cycle), then restore the idle ROM. Runs on mac.local; waits for the console to be free.
# A run whose smart-plug call failed never started, so it is retried (up to 3 tries, OUTDIR, OUTDIR-r2, OUTDIR-r3).
cd ~/T64-build/i16-sc64-cpuprof || exit 1
export T64_GUEST_DEADLINE=${T64_GUEST_DEADLINE:-1300}
export T64_SC64_HOLD_PATH=$HOME/T64-build/scan32-v4/state/cdb3-hold.json
while pgrep -f 's0-long51[2]-full' >/dev/null || pgrep -f 'coldru[n]' >/dev/null; do sleep 5; done
run() { local s d t; for t in 1 2 3; do d=$2; [ $t -gt 1 ] && d=$2-r$t
  s=$(timeout 1560 caffeinate -i python3 coldrun-soft.py "$1" "$d" 2>&1 | grep -o '"status": *"[^"]*"' | tail -1); echo "$d $s"
  case $s in *cart_not_reenumerated*) sleep 10;; *) return;; esac; done; }
while [ $# -ge 2 ]; do run "$1" "$2"; shift 2; done
I=$HOME/T64-build/i16-sc64-idle; N=$(ls -d $I/run-* | sed 's/.*run-//; s/-r.*//' | sort -n | tail -1)
run $I/idle.z64 $I/run-$((N+1))
