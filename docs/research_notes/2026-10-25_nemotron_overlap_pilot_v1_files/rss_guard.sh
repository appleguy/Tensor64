#!/bin/zsh
# sample RSS (MB) of the pilot contain processes every 5 s; kill any above 30 GB (by PID) and stop when none remain
P=/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/overlap_pilot
log=$1
sleep 2
while true; do
  line=$(ps -axo pid=,rss=,args= | rg 'overlap_pilot/contain -mode' | rg -v 'rg |time -l' | awk '{printf "%s:%d ", $1, $2/1024}')
  [[ -z "$line" ]] && break
  echo "$(date +%T) $line" >> $log
  for pr in ${(z)line}; do pid=${pr%%:*}; mb=${pr##*:}; (( mb > 30000 )) && { echo "KILL $pid at ${mb} MB" >> $log; kill $pid; }; done
  sleep 5
done
