#!/bin/bash
# sd_table.sh [IMAGEDIR]   put the image's Engram table on the SD card and check it by reading it back. Runs on mac.local with nothing else using the console.
# The file is named by its content (gen_map.py puts the same name in the program), so an older model's table is never taken for this one.
# The console is switched off first: the SD tool refuses to touch the card while it is on.
S="$HOME/T64-build/sd-work"; mkdir -p "$S"    # not /tmp: macOS deletes files there
DEP="$HOME/T64-build/scan32-v4/dist/summercart64_payload/host-tools/sc64deployer -p ftdi://s:0x0403:0x6014:SC64A9NQ69"; D=${1:-$HOME/T64-build/n1/img}; C=$S/t64-table-check.bin
F=$(sed -n 's/^#define N1_TABLE "\(.*\)"$/\1/p' "$D/n1_map.h"); H=$(zhash "$D/engram_rows.bin" | cut -c1-12)
[ "$F" = "t64n1/engram-$H.bin" ] || { echo "n1_map.h names '$F', the table is $H"; exit 1; }
plug() { for t in 1 2 3; do ssh -o BatchMode=yes studio /usr/local/bin/python3 /Volumes/sNVM/Ops/tools/n64-plug $1 2>&1 | tail -1 | grep "switch=" && return; sleep 10; done; echo "plug $1 failed"; return 1; }
same() { rm -f $C; $DEP sd download "$F" $C </dev/null >/dev/null 2>&1 && cmp "$D/engram_rows.bin" $C; }
while pgrep -f 's0-long51[2]-full' >/dev/null || pgrep -f 'coldru[n]' >/dev/null; do sleep 5; done   # as run_console.sh: never cut the power under another run
plug off || exit 1
sleep 5
if ! same; then
  $DEP sd mkdir t64n1 </dev/null >/dev/null 2>&1; $DEP sd upload "$D/engram_rows.bin" "$F" </dev/null 2>&1 | tr '\r' '\n' | tail -1; fi
same && echo "SD table verified: $F"; r=$?
rm -f $C; plug on; exit $r
