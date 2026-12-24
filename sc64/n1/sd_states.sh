#!/bin/bash
# sd_states.sh DIR   put DIR/state.bin on the SD card as t64n1/states-<image>.bin (the name in DIR/n1_map.h) and check it by reading it back.
# A ROM that the stored prompt states do not fit reads them from this file (n1_state.h). Runs on mac.local with nothing else using the console;
# the console is switched off first, as in sd_table.sh.
S="$HOME/T64-build/sd-work"; mkdir -p "$S"    # not /tmp: macOS deletes files there
DEP="$HOME/T64-build/scan32-v4/dist/summercart64_payload/host-tools/sc64deployer -p ftdi://s:0x0403:0x6014:SC64A9NQ69"; D=${1:?dir}; C=$S/t64-states-check.bin
I=$(sed -n 's/^#define N1_IMAGE "\(.*\)"$/\1/p' "$D/n1_map.h"); [ -n "$I" ] && [ -f "$D/state.bin" ] || { echo "no N1_IMAGE or state.bin in $D"; exit 1; }
F="t64n1/states-$I.bin"
ls "$D"/*.needs-states >/dev/null 2>&1 || { echo "the states are in the ROMs, nothing to upload"; exit 0; }   # mkrom.py leaves that mark
while pgrep -f 's0-long51[2]-full' >/dev/null || pgrep -f 'coldru[n]' >/dev/null; do sleep 5; done   # as run_console.sh: never cut the power under another run
plug() { for t in 1 2 3; do ssh -o BatchMode=yes studio /usr/local/bin/python3 /Volumes/sNVM/Ops/tools/n64-plug $1 2>&1 | tail -1 | grep "switch=" && return; sleep 10; done; echo "plug $1 failed"; return 1; }
plug off || exit 1
sleep 5
if [ "${T64_RELEASE:-}" != 1 ] && [ -f "$HOME/T64-build/releases/$I.image" ] && rm -f $C && $DEP sd download "$F" $C </dev/null >/dev/null 2>&1 && ! cmp -s "$D/state.bin" $C; then
    echo "HELD $F: a release uses it (T64_RELEASE=1 replaces it)"; rm -f $C; plug on; exit 1; fi
$DEP sd mkdir t64n1 </dev/null >/dev/null 2>&1; $DEP sd upload "$D/state.bin" "$F" </dev/null 2>&1 | tr '\r' '\n' | tail -1
rm -f $C; $DEP sd download "$F" $C </dev/null >/dev/null 2>&1 && cmp "$D/state.bin" $C && echo "states verified: $F"; r=$?
rm -f $C; plug on; exit $r
