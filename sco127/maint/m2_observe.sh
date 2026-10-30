#!/bin/bash
# Read-only observation of the M2: no input events, no app control.
echo "== clock"; date -u +%FT%TZ
echo "== user/host"; whoami; hostname
echo "== HID idle (s)"; ioreg -c IOHIDSystem | awk '/HIDIdleTime/ {printf "%.1f\n", $NF/1000000000; exit}'
echo "== front app"; lsappinfo front 2>&1; lsappinfo info -only name "$(lsappinfo front 2>/dev/null)" 2>&1 | head -3
echo "== console user / session lock"; stat -f '%Su' /dev/console; ioreg -n Root -d1 -a 2>/dev/null | grep -A1 -i CGSSessionScreenIsLocked | head -3
echo "== chrome-family processes"; ps -axo pid,etime,command | grep -i -E "Google Chrome|Chrome Beta" | grep -v grep | cut -c1-200 | head -20
echo "== codex / rig processes"; ps -axo pid,etime,command | grep -i -E "codex|openrig|rig " | grep -v grep | cut -c1-200 | head -20
echo "== display sleep / caffeinate"; pmset -g assertions 2>&1 | head -12
