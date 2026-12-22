#!/bin/bash
# run_step3.sh ROM OUTDIR   after any queued console run: put the Engram table on the SD card once, then run_console.sh. Runs on mac.local.
while pgrep -f 's0-long51[2]-full' >/dev/null || pgrep -f 'run_consol[e].sh' >/dev/null; do sleep 5; done
DEP="$HOME/T64-build/scan32-v4/dist/summercart64_payload/host-tools/sc64deployer -p ftdi://s:0x0403:0x6014:SC64A9NQ69"; F=t64n1/engram-mcS4096.bin
if ! $DEP sd stat $F 2>&1 | rg -q 536870912; then $DEP sd mkdir t64n1; time $DEP sd upload ~/T64-build/n1/img/engram_rows.bin $F 2>&1 | tail -2; fi
$DEP sd stat $F
bash ~/T64-build/n1/run_console.sh "$1" "$2"
