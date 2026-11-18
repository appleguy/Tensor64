# D640 delayed selective INT3 QAT result

Done: selective INT3 QAT passed the heldout gate; paired scores are MEASURED-PHYS quality BPB only.

| Set | N | INT4 paired BPB | Selective INT3 BPB | Relative change |
|---|---:|---:|---:|---:|
| heldout200 | 200 | 1.6240882916 | 1.6311532223 | +0.4350% |
| fixed95 | 95 | 2.0666773113 | 2.0672909837 | +0.0297% |

Run item 05: WRX80 GPU2 only; initialized from `/Volumes/Vault/Tensor64/d640-step50000/final.pt` (SHA256 `1676a867c0a584d5a9dcdfd75be67256a593285b1c7b0d113405cd4803529477`); seed1996, 1200 steps, LR1e-4/WSD, seq512, batch16, grad-accum32, coalesce1, same mix/data; QAT activated at step600, 47 census tensors INT3 and remaining tensors Q15 INT4. Completed rc=0, 314,572,800 tokens, validation NLL2.7761, 0 nonfinite, 5,501.55s, 57,179 tok/s; checkpoints steps200/400/600/800/1000/final.

Checkpoint `/Volumes/Vault/Tensor64/d640-int3-qat-q50/final.pt`, SHA256 `5dab9ac97e3e1ac971667815d22500a98f8316299686c928fb4b92bfdd60d434`; `SHA256SUMS` verified. Export: `review_pack/export_ckpt.py`, schema `t64-g3-export-v1`, checkpoint SHA above, architecture SHA `315ec5b67d99d98d2f25f4c19b49f1ddad15d64aab5cedce488774a0ce3b20bf`, tokenizer SHA `27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611`, context256; export structural validation only, numerical equivalence not established. CPU scoring used `review_pack` `cond_gap_nll`; same paired INT4 reference and exact host sampler bytes.

Sampler SHA256: fixed95 `1e8b5f752c862b684f54eb37da274188d140510c8f7172f2f6692bb616428a13`; heldout200 IDs `050003669fcecf7a947e05330e8450e6f4cecfd124917cb8dc626c1dea68ee36`; panel391 IDs `62a96f1343b60be094001cbd48970f088741c0ec2bd2207b980b6d0d55715a4c`. Gate `heldout200 <= +1.0%` passed; decision adopt.

The requested unquantized control after item03 was already run as queue item04, so no duplicate was added: SFT-init, 1200 steps, seed1996, same data/LR/settings, QAT disabled; heldout200 1.365022 vs INT4 1.379014 (+1.0250% INT4 effect), fixed95 1.628488 vs INT4 1.637098 (+0.5287%). GPU2 queue runner PID1700137 remains active on the standing fallback; GPU0/1 untouched.

## Independent lead replay (2026-11-18)

Rehashed both Vault checkpoints against their export manifests and checksum
lists. Verified all three frozen review-set byte hashes and identity of the
95 fixed and 391 panel score rows, then ran the canonical
`codesign/binding_chain_750/ecz3_int3score/report_review_bpb.py` on
`AI_Agent_Runtime/tmp/int3_qat_score/scores/int4` and
`AI_Agent_Runtime/tmp/int3_qat_q50_score/scores/int3_qat`. The regenerated
JSON is byte-identical to `paired_bpb.json`. The JSON key
`int3_clipped_bits_per_byte` is the shared report's historical label, not
evidence that this arm was clip-only.

“Adopt” is the **CPU quality gate** for this delayed-QAT arm, not console or
production admission. The paired reference is INT4 from step 50,000, not a
matched INT4 retrain from item 05. The INT3 scorer substitutes the selected
47 matrices in a PyTorch Q6/Q15 emulation; the export manifest explicitly
does not establish numerical equivalence. Before production promotion,
retain the exact mixed INT3/INT4 packed export and regenerate a byte-exact C
sampler reference from it. Do not spend GPU time repeating the completed
quality gate to obtain that artifact.

## Real-checkpoint packed INT3 matrices and C replay

The host exporter `experiments.t64_quality.export_dense_int3_q15` retained
all 47 hot matrices from the exact delayed-QAT checkpoint as 4,562,880 B
of dense INT3 bitplanes and big-endian Q0.15 scales. It keeps the Q6/Q15
scorer's FP32 code selection and signed round/clip policy, not FP16 scale
storage and not clipping a prior INT4 export. The separate C reader checked
all 12,042,240 codes and 23,520 scales. On four deterministic activations per
matrix, all 80,128 reconstructed FP32 output values matched the CPU scorer
bitwise. Integer dot scaling uses floor per tile, including negatives.
The dense payload is 1,505,280 B smaller than the same tensor geometry in
nibble INT4, before any mixed-bank padding or alignment.

The rehashed binary manifest is `dense_int3_q15_matrix_parity.json`.
This is matrix-level C parity with generated activations, **not**
the mixed-bank export or end-to-end sampler result. The next gate is
placing these replacements in a tagged format with exact nonselected INT4
asset provenance and running the full C sampler on the resulting bank.
No runtime files, devices, or GPU admissions changed for this test.

## Tagged mixed runtime bank (offline layout)

The checkpoint-matched INT4 export and 47 INT3 payloads are assembled into a
self-contained RAM/SD asset set. The five groups use a new `T64MOE31` magic
and per-layer width masks; they cannot be read as legacy INT4 groups. An
independently compiled C parser located all 70 matrix extents. All 47 INT3
payloads and 23 shared INT4 code/scale spans matched their source bytes.
All 100 expert records, the ten layer tails, and eight other runtime assets
are byte-identical to the pinned INT4 export. The group files shrank by a
total of 1,505,280 bytes, including actual packing/alignment. This is a
bank-size delta, not a measured RDRAM, timing, or per-token traffic claim.

See `mixed_bank_c_layout_parity.json`. The current host sampler does not
consume the new format yet; full-model numerical parity remains open.
