#!/bin/bash
# usage: run_ares.sh <rom.z64> <name> [timeout_s]  -> prints SRAM log
ROM=$1; NAME=$2; TMO=${3:-1500}
export DISPLAY=:99 HOME=/home/user/aresHome
pgrep Xvfb >/dev/null || (Xvfb :99 -screen 0 1024x768x24 >/dev/null 2>&1 &)
sleep 1
D=/home/user/data/runs; mkdir -p $D
cp "$ROM" $D/$NAME.z64
python3 - <<PY
d=open("$D/$NAME.z64","r+b"); d.seek(0x3b); d.write(b"NZL"); d.close()
PY
rm -f $D/$NAME.ram
cd $D
setsid timeout $TMO /home/user/ares-build/rundir/bin/ares --system "Nintendo 64" --no-file-prompt --setting Audio/Driver=None --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=true $NAME.z64 > $NAME.ares.log 2>&1 &
APID=$!
S=$(date +%s)
until strings $D/$NAME.ram 2>/dev/null | grep -q "SMOL_RUN_DONE\|SMOL_ERROR"; do
  sleep 5; [ $(( $(date +%s) - S )) -gt $TMO ] && { echo TIMEOUT; break; }
done
pkill -f "[b]in/ares .*$NAME.z64"
echo "wall_s=$(( $(date +%s) - S ))"
strings -n 4 $D/$NAME.ram | cut -c1-500
