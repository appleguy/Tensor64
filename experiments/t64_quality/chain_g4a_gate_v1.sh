#!/bin/bash
# G4a: copy screened_g4a to NVM, then Go g4agate (year/archaic/OCR). Marker G4A_GATE_CHAIN_DONE / FAILED in log.
G=/Volumes/NVM/Tensor64-Private/working/t64-corpus/g3_mac_20261021; W=/Volumes/NVM/Tensor64-Data/g4a_work
exec >> $W/gate_chain.log 2>&1
echo "start $(date)"
mkdir -p $W/screened_nvm $W/gated || exit 1
rsync -a $G/screened_g4a/ $W/screened_nvm/ || { echo G4A_GATE_CHAIN_FAILED copy; exit 1; }
echo "copied $(date) $(ls $W/screened_nvm/*.jsonl | wc -l) jsonl"
/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/go/g4agate/g4agate -in $W/screened_nvm -out $W/gated -workers 10 || { echo G4A_GATE_CHAIN_FAILED gate; exit 1; }
echo "G4A_GATE_CHAIN_DONE $(date)"
