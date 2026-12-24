#!/bin/bash
# sd_ask.sh DIR   put the typed-question card files (DIR/card/*.bin: stored cards and search index) in the SD card's t64n1/ and check each by
# reading it back. Files already there and equal are left alone. Runs on mac.local with nothing else using the console; it is switched off first.
# Card files are named by the model image. Once a release uses an image (~/T64-build/releases/<image>.image, from sd_demo.sh), a file of that image
# that differs is not replaced unless T64_RELEASE=1.
S="$HOME/T64-build/sd-work"; mkdir -p "$S"    # not /tmp: macOS deletes files there
DEP="$HOME/T64-build/scan32-v4/dist/summercart64_payload/host-tools/sc64deployer -p ftdi://s:0x0403:0x6014:SC64A9NQ69"; D=${1:?dir}; C=$S/t64-ask-check.bin
ls "$D"/card/*.bin >/dev/null 2>&1 || { echo "no card files in $D/card"; exit 1; }
I=$(sed -n 's/^#define N1_IMAGE "\(.*\)"$/\1/p' "$D/n1_map.h"); held=; [ "${T64_RELEASE:-}" = 1 ] || [ ! -f "$HOME/T64-build/releases/$I.image" ] || held=1
while pgrep -f 's0-long51[2]-full' >/dev/null || pgrep -f 'coldru[n]' >/dev/null; do sleep 5; done
plug() { for t in 1 2 3; do ssh -n -o BatchMode=yes studio /usr/local/bin/python3 /Volumes/sNVM/Ops/tools/n64-plug $1 2>&1 | tail -1 | grep "switch=" && return; sleep 10; done; echo "plug $1 failed"; return 1; }
plug off || exit 1
sleep 5
$DEP sd mkdir t64n1 </dev/null >/dev/null 2>&1; bad=0
for f in "$D"/card/*.bin "$D"/card/*.i4; do [ -f "$f" ] || continue; n=t64n1/$(basename "$f")   # .i4: the faces, only with T64_HIRES=1
    rm -f $C; have=; ! $DEP sd download "$n" $C </dev/null >/dev/null 2>&1 || have=1
    if [ -n "$have" ] && cmp -s "$f" $C; then echo "card ok (kept) $n"; continue; fi
    if [ -n "$have" ] && [ -n "$held" ]; then echo "card HELD $n: a release uses it (T64_RELEASE=1 replaces it)"; bad=1; continue; fi
    # The ROM takes a file only in one piece, and the card writes a new file into the first free holes: the 15 MB facts32 file came out in pieces
    # ("FACTS,no facts, stage 32"), also under a new name. So a filler first takes the holes, the file lands after it, and the filler is removed.
    $DEP sd rm "$n" </dev/null >/dev/null 2>&1
    if [ "$(wc -c < "$f")" -gt 4194304 ]; then
        mkfile -n ${T64_FILL:-96}m $S/t64-fill.bin && $DEP sd upload $S/t64-fill.bin t64n1/fill.tmp </dev/null 2>&1 | tr '\r' '\n' | tail -1; fi
    $DEP sd upload "$f" "$n" </dev/null 2>&1 | tr '\r' '\n' | tail -1
    $DEP sd rm t64n1/fill.tmp </dev/null >/dev/null 2>&1; rm -f $S/t64-fill.bin
    rm -f $C; if $DEP sd download "$n" $C </dev/null >/dev/null 2>&1 && cmp -s "$f" $C; then echo "card ok $n"; else echo "card BAD $n"; bad=1; fi
done
rm -f $C; plug on; exit $bad
