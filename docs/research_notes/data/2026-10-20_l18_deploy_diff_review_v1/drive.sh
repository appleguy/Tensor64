#!/bin/zsh
# L18 review CLI runs (CPU). Usage: drive.sh; outputs under $D/runs
set -u
D="/Volumes/NVM/AI Agent Runtime/tmp/t64-l18rev"; R="$D/runs"; PY=/opt/anaconda3/bin/python3
cd "/Volumes/NVM/AI Coding Projects/Tensor64"
C=(--data-dir "/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_probe/tokens" --tokenizer "/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder/ladder_data/tokenizer"
   --mix fineweb=1.0,tinystories=0,instruct=0,persona=0 --device cpu --batch-size 2 --seq-len 32 --log-every 1 --val-every 1000 --val-seqs 4
   --no-persona-eval --qat-start-frac 0.6 --warmup 2 --lr 1e-3)
DENSE='{"d_model":64,"head_dim":16,"n_heads":4,"n_kv_heads":2,"n_physical_layers":2,"loops":2,"shared_ffn_hidden":128,"use_moe":false,"use_engram":false,"engram_v2":{"orders":[2,3],"heads":2,"d_head":16,"rows":[257,509],"table_bits":4,"seed":0}}'
MOE='{"d_model":64,"head_dim":16,"n_heads":4,"n_kv_heads":2,"n_physical_layers":2,"loops":2,"shared_ffn_hidden":64,"use_moe":true,"num_experts":4,"expert_ffn_hidden":64,"top_k":1,"route_mode":"per_layer","moe_route_source":"prev_token_early","moe_telemetry":true,"use_engram":false,"engram_v2":{"orders":[2,3],"heads":2,"d_head":16,"rows":[257,509],"table_bits":4,"seed":0}}'
rm -rf "$R"; mkdir -p "$R"
run() { local name=$1; shift; echo "== $name"; $PY "$D/run_trainer.py" "$@" > "$R/$name.log" 2>&1; echo "exit=$?"; tail -2 "$R/$name.log"; }
# Q1: AdamW bit-identity old vs new
for A in dense moe; do
  ARCH=$DENSE; [[ $A == moe ]] && ARCH=$MOE
  for W in old new; do run q1_${A}_$W $W 0 "${C[@]}" --arch "$ARCH" --steps 5 --ckpt-every 5 --save-dir "$R/q1_${A}_$W"; done
done
# Q2: resume. Uninterrupted 6 steps with snapshot of latest.pt at step 3, then resume from that snapshot.
for O in adamw normuon; do
  run q2_${O}_full new 3 "${C[@]}" --arch "$DENSE" --steps 6 --ckpt-every 3 --optimizer $O --save-dir "$R/q2_${O}_full"
  mkdir -p "$R/q2_${O}_resumed"; cp "$R/q2_${O}_full/latest_step3.pt" "$R/q2_${O}_resumed/latest.pt"
  run q2_${O}_resumed new 0 "${C[@]}" --arch "$DENSE" --steps 6 --ckpt-every 3 --optimizer $O --save-dir "$R/q2_${O}_resumed"
done
# Q2b: cross-kind resume must fail loudly
for P in "adamw normuon" "normuon adamw"; do
  set -- ${=P}; mkdir -p "$R/q2x_$1_into_$2"; cp "$R/q2_$1_full/latest_step3.pt" "$R/q2x_$1_into_$2/latest.pt"
  run q2x_$1_into_$2 new 0 "${C[@]}" --arch "$DENSE" --steps 6 --ckpt-every 3 --optimizer $2 --save-dir "$R/q2x_$1_into_$2"
done
# Q3: muon kind on torch 2.3.1
run q3_muon_231 new 0 "${C[@]}" --arch "$DENSE" --steps 2 --ckpt-every 2 --optimizer muon --save-dir "$R/q3_muon_231"
