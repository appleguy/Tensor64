#!/bin/bash
# sd_table.sh   put the Engram table on the SD card once. Runs on mac.local with nothing else using the console.
# The console is switched off first: the SD tool refuses to touch the card while it is on. The next cold run switches it back on.
DEP="$HOME/T64-build/scan32-v4/dist/summercart64_payload/host-tools/sc64deployer -p ftdi://s:0x0403:0x6014:SC64A9NQ69"; F=t64n1/engram-mcS4096.bin
plug() { for t in 1 2 3; do ssh -o BatchMode=yes studio /usr/local/bin/python3 /Volumes/sNVM/Ops/tools/n64-plug $1 2>&1 | tail -1 | grep "switch=" && return; sleep 10; done; echo "plug $1 failed"; return 1; }
plug off || exit 1
sleep 5
if ! $DEP sd stat $F </dev/null 2>&1 | grep -q 536870912; then
  $DEP sd mkdir t64n1 </dev/null; time $DEP sd upload ~/T64-build/n1/img/engram_rows.bin $F </dev/null 2>&1 | tr '\r' '\n' | tail -2; fi
$DEP sd stat $F </dev/null; r=$?
plug on; exit $r
