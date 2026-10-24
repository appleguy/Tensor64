#!/bin/bash
# G4a family dedup on NVM (gated rows only): Rust pass A -> Go lshband -> write. Marker G4A_DEDUP_DONE / FAILED in log.
W=/Volumes/NVM/Tensor64-Data/g4a_work; T=/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality
cd $T; exec >> $W/dedup_chain.log 2>&1; echo "start $(date)"
export T64_GO_LSH=$T/go/lshband/lshband T64_GO_RUST=/Volumes/NVM/AI_Agent_Runtime/tmp/t64-data/target-native/release/t64-pipeline-rust-v1 T64_GO_LSH_OUT=$W/lsh_out
mkdir -p $W/lsh_out
python3 -u rust/g2_dedup_rust_v1.py --binary $T64_GO_RUST --threads 12 --workers 8 $W/gated $W/dedup_g4a $W/scratch_dedup $(cat $W/file_order_g4a.txt) || { echo G4A_DEDUP_FAILED $(date); exit 1; }
echo "G4A_DEDUP_DONE $(date)"
