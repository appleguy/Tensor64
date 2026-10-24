#!/bin/bash
# After the Rust build-root on NVM: locked-eval (Rust) -> zhash -> receipt tables. Active processing stays on NVM (owner 2026-10-23).
# Marker in $LOG: CHAIN2_DONE or CHAIN2_FAILED <step>.
G=/Volumes/NVM/Tensor64-Private/working/t64-corpus/g3_mac_20261021; W=/Volumes/NVM/Tensor64-Data/g3_work
Q=/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality; R=/Volumes/NVM/AI_Coding_Projects/Tensor64
TOK=/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1
BIN=/Volumes/NVM/AI_Agent_Runtime/tmp/t64-data/target-native/release/t64-pipeline-rust-v1
LOG=$G/logs/chain2_post_build.log; exec >> $LOG 2>&1
fail(){ echo "CHAIN2_FAILED $1 $(date)"; exit 1; }
echo "chain2 start $(date)"
while pgrep -f "t64-pipeline-rust-v1 build-root" >/dev/null; do sleep 30; done
[ -f $W/root_b/build_manifest.json ] || fail build_no_manifest
echo "root built $(date)"; cat $W/root_b/build_manifest.json | head -c 1500; echo
zrun batch -- env RAYON_NUM_THREADS=20 python3 -u $Q/rust/g2_locked_eval_rust_v1.py $W/root_b $TOK --binary $BIN --scratch $W/locked_scratch --threads 20 > $G/logs/locked_eval_root_b.log 2>&1
tail -n 20 $G/logs/locked_eval_root_b.log
grep -q LOCKED_EVAL $G/logs/locked_eval_root_b.log || fail locked_eval
(cd $W/root_b && zrun batch -- zhash -j 12 -r . > $W/root_b.sha256) || fail zhash
mkdir -p $G/receipt_work && ln -sfn $W/dedup_g3 $G/receipt_work/final && ln -sfn $G/screened $G/receipt_work/screened && cp $G/logs/locked_eval_root_b.log $G/receipt_work/locked_eval_g1.log
python3 $Q/g2_receipt_tables_v1.py --root $W/root_b --sha-list $W/root_b.sha256 --output $R/docs/research_notes/2026-10-21_g3_receipt_tables_v1.md $G/receipt_work || echo "receipt tables failed (non-fatal)"
echo "CHAIN2_DONE $(date)"
