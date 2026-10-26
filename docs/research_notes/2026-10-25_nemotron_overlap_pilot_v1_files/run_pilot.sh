#!/bin/zsh
# usage: run_pilot.sh LABEL QUERY_DIR [LIST]; feeder (3 pipes, 2 copies) + contain -n 13 and -n 8, 3 workers each, nice 10.
zmodload zsh/datetime
P=/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/overlap_pilot
label=$1; qdir=$2; list=${3:-$P/objects_local.txt}
OUT=$P/run_$label; mkdir -p $OUT; : > $OUT/ledger.jsonl
echo "label $label qdir $qdir list $list start $(date '+%F %T %Z')" > $OUT/run.log
T0=$EPOCHREALTIME
$P/nemofeed feed -list $list -k 3 -copies 2 -dir $OUT/fifo -ledger $OUT/ledger.jsonl 2> $OUT/feed.err &
FP=$!
until [[ -p $OUT/fifo/c1_02.jsonl ]]; do sleep 0.2; done
/usr/bin/time -l nice -n 10 $P/contain -mode shingle -n 13 -w 3 -in $qdir -out $OUT/m1.json $OUT/fifo/c0_00.jsonl $OUT/fifo/c0_01.jsonl $OUT/fifo/c0_02.jsonl > $OUT/m1.out 2> $OUT/m1.err &
P1=$!
/usr/bin/time -l nice -n 10 $P/contain -mode shingle -n 8 -w 3 -in $qdir -out $OUT/m2.json $OUT/fifo/c1_00.jsonl $OUT/fifo/c1_01.jsonl $OUT/fifo/c1_02.jsonl > $OUT/m2.out 2> $OUT/m2.err &
P2=$!
wait $P1; E1=$EPOCHREALTIME
wait $P2; E2=$EPOCHREALTIME
wait $FP; FE=$?; E3=$EPOCHREALTIME
printf "contain13 wall %.2f s, contain8 wall %.2f s, feeder exit %d at %.2f s\n" $((E1-T0)) $((E2-T0)) $FE $((E3-T0)) >> $OUT/run.log
echo "end $(date '+%F %T %Z')" >> $OUT/run.log
