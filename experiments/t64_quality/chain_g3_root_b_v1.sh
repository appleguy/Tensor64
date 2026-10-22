#!/bin/bash
# Unattended chain (owner 2026-10-21: launch, park until Fri 4 AM): after the Mac dedup finishes -> registry -> root_b build -> locked-eval -> sha list -> receipt.
# Heavy steps go through pueue (zrun batch) at background QoS (E-cores). Log: $G/logs/chain_root_b.log ; marker CHAIN_ROOT_B_DONE or CHAIN_FAILED <step>.
G=/Volumes/NVM/Tensor64-Private/working/t64-corpus/g3_mac_20261021; Q="/Volumes/NVM/AI Coding Projects/Tensor64/experiments/t64_quality"
TOK=/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1
LOG=$G/logs/chain_root_b.log; exec >> $LOG 2>&1
fail(){ echo "CHAIN_FAILED $1 $(date)"; exit 1; }
echo "chain start $(date)"
while [ ! -f $G/dedup_g3/dedup_counts.json ]; do sleep 120; done
echo "dedup done $(date)"; cat $G/dedup_g3/dedup_counts.json | head -c 600; echo
NEW=$(python3 - <<PY
fs=open("$G/file_order_g3all.txt").read().split()
print(" ".join(fs[129:]))
PY
)
python3 "$Q/g2_make_registry_v1.py" $G/registry_g3_v1.json $NEW || fail registry
[ -e $G/root_b ] && fail root_b_exists
cat > $G/chain_step_build.sh <<EOS
#!/bin/bash
exec taskpolicy -b nice -n 15 python3 -u "$Q/g2_build_root_v1.py" $G/dedup_g3 $G/root_b $TOK $G/registry_g3_v1.json $NEW
EOS
chmod +x $G/chain_step_build.sh
zrun batch -- $G/chain_step_build.sh && echo "build submitted" 
# zrun returns when queued or finished? wait for manifest
while [ ! -f $G/root_b/build_manifest.json ]; do sleep 300; pgrep -f g2_build_root_v1 >/dev/null || { [ -f $G/root_b/build_manifest.json ] || fail build_died; }; done
echo "root built $(date)"
cat > $G/chain_step_eval.sh <<EOS
#!/bin/bash
exec taskpolicy -b nice -n 15 python3 -u "$Q/g2_locked_eval_v1.py" $G/root_b $TOK/tokenizer.json
EOS
chmod +x $G/chain_step_eval.sh
zrun batch -- $G/chain_step_eval.sh > $G/logs/locked_eval_root_b.log 2>&1
grep -q LOCKED_EVAL $G/logs/locked_eval_root_b.log || fail locked_eval
(cd $G/root_b && zhash -r . > ../root_b.sha256) || fail zhash
mkdir -p $G/receipt_work && ln -sfn $G/dedup_g3 $G/receipt_work/final && ln -sfn $G/screened $G/receipt_work/screened && cp $G/logs/locked_eval_root_b.log $G/receipt_work/locked_eval_g1.log
python3 "$Q/g2_receipt_tables_v1.py" --root $G/root_b --sha-list $G/root_b.sha256 --output "/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-21_g3_receipt_tables_v1.md" $G/receipt_work || echo "receipt tables failed (non-fatal)"
echo "CHAIN_ROOT_B_DONE $(date)"
