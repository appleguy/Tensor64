#!/bin/bash
# 10B-token public-only token slice for rented pods (owner 8:0x PM 10-21: "send at least 3B or even more"): view (10.6B budget) -> exporter (10B train + 75M val), tokens only.
D=/Volumes/NVM/Tensor64-Data/g2/out; Q="/Volumes/NVM/AI Coding Projects/Tensor64/experiments/t64_quality"
TOK=/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1
set -e
[ -e $D/pod10b_view_train ] || taskpolicy -b nice -n 15 python3 -u "$Q/document_corpus_view_v1.py" --root $D/g2_root_a --split train --family general --spec "$Q/view_spec_pod10b_train_v1.json" --output-dir $D/pod10b_view_train
[ -e $D/pod_slice_v2_10b ] || taskpolicy -b nice -n 15 python3 -u "$Q/export_view_slice_v1.py" --root $D/g2_root_a --view-receipt $D/pod10b_view_train/train_general.view_receipt.json --tokenizer $TOK --output $D/pod_slice_v2_10b --train-tokens 10000000000 --val-tokens 75000000
echo POD10B_EXPORT_DONE $(date)
