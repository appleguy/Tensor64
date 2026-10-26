#!/bin/zsh
# Network probe for the three pilot objects: one connection (high), 8 range connections (medium), one connection (low).
cd /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/overlap_pilot
now() { python3 -c 'import time;print(time.time())' 2>/dev/null || date +%s; }
exec > logs/net.log 2>&1
echo "start $(date '+%F %T %Z')"
while IFS=$'\t' read q u s; do
  case $q in
  high|low)
    echo "== $q one connection, $s bytes"
    curl -sS -f -o obj/$q.jsonl.zstd -w "$q conn=1 bytes=%{size_download} time=%{time_total}s speed=%{speed_download} B/s http=%{http_version}\n" "$u"
    ;;
  medium)
    echo "== $q 8 range connections, $s bytes"
    T0=$EPOCHREALTIME
    chunk=$(( (s + 7) / 8 ))
    for i in 0 1 2 3 4 5 6 7; do
      a=$(( i * chunk )); b=$(( a + chunk - 1 )); (( b >= s )) && b=$(( s - 1 ))
      curl -sS -f -r $a-$b -o obj/$q.part$i -w "$q part$i range=$a-$b bytes=%{size_download} time=%{time_total}s speed=%{speed_download} B/s\n" "$u" &
    done
    wait
    T1=$EPOCHREALTIME
    printf "%s 8-conn wall=%.3fs aggregate=%.1f MB/s\n" $q $(( T1 - T0 )) $(( s / (T1 - T0) / 1000000 ))
    cat obj/$q.part{0,1,2,3,4,5,6,7} > obj/$q.jsonl.zstd && rm obj/$q.part*
    ;;
  esac
done < objects.tsv
ls -l obj/
echo "end $(date '+%F %T %Z')"
