#!/bin/bash
# sd_demo.sh ROM [NAME]   copy the demo ROM to the SD card as NAME, default "Tensor64 N1.z64", for the cartridge menu. Runs on mac.local with nothing else using the console; switches the console off first and on again after.
# "Tensor64 N1.z64" and "Tensor64 N1 backup.z64" are release files: refused unless T64_RELEASE=1. A release of the main file first copies the one
# on the card to the backup name. Every release file that is replaced is also kept here in ~/T64-build/releases/, named by its hash.
S="$HOME/T64-build/sd-work"; mkdir -p "$S"    # not /tmp: macOS deletes files there
DEP="$HOME/T64-build/scan32-v4/dist/summercart64_payload/host-tools/sc64deployer -p ftdi://s:0x0403:0x6014:SC64A9NQ69"; F="${2:-Tensor64 N1.z64}"
MAIN="Tensor64 N1.z64"; BACK="Tensor64 N1 backup.z64"; R="$HOME/T64-build/releases"; O=$S/t64-demo-old.z64
[ -f "$1" ] || { echo "no ROM: $1"; exit 1; }
rel=; case "$(printf '%s' "$F" | tr 'A-Z' 'a-z' | sed 's,^/*,,; s,[. ]*$,,')" in   # the card does not tell names apart by case, leading / or trailing dots
    "tensor64 n1.z64") rel=main; F=$MAIN;; "tensor64 n1 backup.z64") rel=back; F=$BACK;; esac
[ -z "$rel" ] || [ "${T64_RELEASE:-}" = 1 ] || { echo "STOP: \"$F\" is a release file. Give a test name, or set T64_RELEASE=1 to release."; exit 3; }
plug() { for t in 1 2 3; do ssh -o BatchMode=yes studio /usr/local/bin/python3 /Volumes/sNVM/Ops/tools/n64-plug $1 2>&1 | tail -1 | grep "switch=" && return; sleep 10; done; echo "plug $1 failed"; return 1; }
while pgrep -f 's0-long51[2]-full' >/dev/null || pgrep -f 'coldru[n]' >/dev/null; do sleep 5; done   # as run_console.sh: never cut the power under another run
plug off || exit 1; sleep 5
$DEP sd ls / </dev/null | head -30
[ "${PIPESTATUS[0]}" = 0 ] || { echo "STOP: the card cannot be listed"; plug on; exit 1; }
stop() { echo "STOP: $*; nothing more is written"; rm -f $O; plug on; exit 4; }
keep() {   # card file -> $O and a copy in $R; 1 if the card has no such file
    rm -f $O; $DEP sd stat "$1" </dev/null >/dev/null 2>&1 || return 1
    $DEP sd download "$1" $O </dev/null >/dev/null 2>&1 || stop "cannot read \"$1\""
    mkdir -p "$R" && cp $O "$R/$(zhash $O | cut -c1-16).z64" || stop "cannot keep a copy of \"$1\""; }
if [ "$rel" = back ]; then keep "$BACK"; fi
if [ "$rel" = main ] && keep "$MAIN" && ! cmp -s "$1" $O; then   # the build being replaced becomes the backup
    cp $O $S/t64-demo-last.z64; keep "$BACK"
    $DEP sd upload $S/t64-demo-last.z64 "$BACK" </dev/null 2>&1 | tr '\r' '\n' | tail -1
    rm -f $O; $DEP sd download "$BACK" $O </dev/null >/dev/null 2>&1; cmp $S/t64-demo-last.z64 $O || stop "the backup copy did not verify"
    echo "previous release is now \"$BACK\""; rm -f $S/t64-demo-last.z64
fi
rm -f $O
rm -f $S/t64-demo-check.z64; $DEP sd upload "$1" "$F" </dev/null 2>&1 | tr '\r' '\n' | tail -1; $DEP sd download "$F" $S/t64-demo-check.z64 </dev/null >/dev/null 2>&1
cmp "$1" $S/t64-demo-check.z64 && echo "SD copy verified"; r=$?
I=$(sed -n 's/^#define N1_IMAGE "\(.*\)"$/\1/p' "$(dirname "$1")/n1_map.h" 2>/dev/null)
if [ $r = 0 ] && [ -n "$rel" ]; then mkdir -p "$R"; cp "$1" "$R/$(zhash "$1" | cut -c1-16).z64"; [ -z "$I" ] || touch "$R/$I.image"; fi   # sd_ask.sh and sd_states.sh then leave this image's card files alone
 rm -f $S/t64-demo-check.z64; plug on; exit $r
