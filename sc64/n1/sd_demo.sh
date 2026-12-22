#!/bin/bash
# sd_demo.sh ROM [NAME]   copy the demo ROM to the SD card as NAME, default "Tensor64 N1.z64", for the cartridge menu. Runs on mac.local with nothing else using the console; switches the console off first and on again after.
DEP="$HOME/T64-build/scan32-v4/dist/summercart64_payload/host-tools/sc64deployer -p ftdi://s:0x0403:0x6014:SC64A9NQ69"; F="${2:-Tensor64 N1.z64}"
plug() { for t in 1 2 3; do ssh -o BatchMode=yes studio /usr/local/bin/python3 /Volumes/sNVM/Ops/tools/n64-plug $1 2>&1 | tail -1 | grep "switch=" && return; sleep 10; done; echo "plug $1 failed"; return 1; }
while pgrep -f 's0-long51[2]-full' >/dev/null || pgrep -f 'coldru[n]' >/dev/null; do sleep 5; done   # as run_console.sh: never cut the power under another run
plug off || exit 1; sleep 5
$DEP sd ls / </dev/null | head -30
rm -f /tmp/t64-demo-check.z64; $DEP sd upload "$1" "$F" </dev/null 2>&1 | tr '\r' '\n' | tail -1; $DEP sd download "$F" /tmp/t64-demo-check.z64 </dev/null >/dev/null 2>&1
cmp "$1" /tmp/t64-demo-check.z64 && echo "SD copy verified"; r=$?; rm -f /tmp/t64-demo-check.z64; plug on; exit $r
