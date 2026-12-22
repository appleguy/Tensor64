#!/bin/bash
# run_console.sh ROM OUTDIR   cold-boot ROM on the SC64, then restore the idle ROM. Runs on mac.local; waits for the console to be free.
cd ~/T64-build/i16-sc64-cpuprof || exit 1
export T64_SC64_HOLD_PATH=$HOME/T64-build/scan32-v4/state/cdb3-hold.json
while pgrep -f 's0-long51[2]-full' >/dev/null || pgrep -f 'coldru[n]' >/dev/null; do sleep 5; done
timeout 560 caffeinate -i python3 coldrun.py "$1" "$2" 2>&1 | grep -o '"status": *"[^"]*"'
I=$HOME/T64-build/i16-sc64-idle; N=$(ls -d $I/run-* | sed 's/.*run-//' | sort -n | tail -1)
echo "idle: $(timeout 560 caffeinate -i python3 coldrun.py $I/idle.z64 $I/run-$((N+1)) 2>&1 | grep -o '"status": *"[^"]*"')"
