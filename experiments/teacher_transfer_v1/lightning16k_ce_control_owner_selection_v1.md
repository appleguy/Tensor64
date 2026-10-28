# Lightning 16K CE-only control — owner-selection packet

Status: selection-ready; not frozen or launch-ready. This packet is the current reconciliation of the earlier planning draft. It authorizes no GPU run. “CE-only” means the baseline has no KD cache; the proposed control still uses QAT so it can be compared with a matched KD+CE+QAT arm later.

## Decision summary

The current recommendation is the Lightning-derived Global-mass 16K tokenizer, SHA-256 b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98. I found no owner selector choosing it over the other candidates. It remains a recommendation, not an owner-selected tokenizer.

Use the owner-selected CDB3-MoE + Engram v2 family as the training candidate, instantiated as Arch A with an untied rank-128 head. The proposed three-seed control is 200,015,872 student positions per seed. The trainer flags and seed list below are proposed pins, not a frozen run contract. The owner should select the tokenizer and approve or revise this control package before the data is rebuilt for training.

| Condition | Current state | Evidence and remaining work |
|---|---|---|
| Lightning 16K tokenizer | Candidate built; final choice not selected | Global-mass is recommended. Exact alternatives and panel measurements are below. |
| Q16 source membership | Source receipts and a train-only Stage 1 receipt exist | 297 current sidecar matches were excluded. The 178 legacy train hits and four validation hits remain unmapped; keep the comparison UNCLEAN / owner-accepted residual risk. |
| Trainer-ready 16K data | Not ready | The available trainer staging manifest still uses the old 8K tokenizer. No new 16K train/validation shards or shared window-replay record were verified. |
| Candidate geometry | Proposed | Arch A, rank-128 untied head. This is a training candidate, not a claim that the model fits N64 RDRAM. |
| Trainer source | Pinned and unchanged | Commit 6813b0d8; current trainer SHA-256 ce6a78679a129d4a14f8fb6a542758561c32daf8d365936ac0b876c01fb34b98. |
| QAT/deployed arithmetic | Not ready | G3 tile storage is a proposal; the byte-exact scale bridge and zero/tiny-tile behavior are unresolved. |
| Evaluation membership | Pilot panel pinned; final confirmation/lockbox membership incomplete | Stage A can be the fixed pilot panel, with the existing UNCLEAN qualifier. |
| RTX 4090 training envelope | Analytic floor only; peak and time unmeasured | A bounded profile after owner selection is required before a full seed. |

The owner has accepted the residual leakage risk and lifted the operational hold for existing Lightning work. The receipt’s older hold field records unresolved legacy evidence; it is not a new operational hold. The separate General-root scan found 178 documents with raw locked-prompt text in train and four in validation, without a crosswalk to current Q16. The repaired Q16 scan excluded 297 current sidecar matches from this tokenizer receipt; it also found 11 documents / 15 exact pairs and 287 documents / 419 containment-plus-answer review pairs, which remain review candidates rather than confirmed contamination. Exact 13-word subspan matching found no Q16 train or selection hits under that check, but pretraining-window MinHash, semantic/source-family overlap and SFT all-turn overlap remain untested. Keep all teacher comparisons marked UNCLEAN, exclude known matches, and never train on locked or held-out evaluation data. These gaps are evidence limitations, not a new hold for the owner-authorized Lightning work. The owner’s standing authorization covers private research training, not release or redistribution.

## Tokenizer and Q16 membership

The candidate tokenizer file is /Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_tokenizer_stage1_v1/train_only_clean_04/global_mass.tokenizer.json, SHA-256 b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98. On the clean04 train-only mix (HOST, tokenizer-only), it measured 4.213646 bytes per non-special token, 91.0840% pooled aligned rows, and 93.3861% selected Lightning-token occurrence share. Occurrence share is not teacher softmax probability mass.

The separate 64-document Stage A proposal panel (HOST, tokenizer-only) measured:

| 16K candidate | Bytes per non-special token | Alignment to full Lightning | Lightning-token occurrence retention |
|---|---:|---:|---:|
| Reference-1888, SHA 1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db | 3.742449 | 85.4546% | 86.8667% |
| Lightning-derived Global-mass, SHA b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98 | 3.897027 | 89.1327% | 91.4784% |
| Lightning-derived Merge-closed, SHA edf7703a671dbdf7df857b7ce631067e022154f55fab3f37004afff7fda4e617 | 3.815223 | 87.2023% | 88.6805% |

The panel has no Stage A flag IDs, so full and currently-unflagged figures are identical only because zero rows are flagged; this is not a clean-data result. Do not substitute the LFM-derived Global-mass tokenizer or its metrics here. Dory copy-only work was canceled by the owner and is not a gate.

Q16 source membership currently available:

- Training export: 219,260 documents / 900,002,942 UTF-8 bytes. Export manifest SHA-256 8ad1a062a00622dab959b33a62c0a8ba6c6e3af4292184f1baf976d8afca0d4f; selected-document hash-list SHA-256 0419fcfd11d6816685f2060e7632f887b80b6ca8bc4be9f6f0491686dc69473c; selection receipt SHA-256 98c311e981732d2b45f0d61b435509914710af2caf6bd99d391e6ae53f85e1a5.
- Separate validation membership: 968 documents / 4,004,778 UTF-8 bytes. tuning_doc_hashes.txt SHA-256 ad0c40aa1fc80ca94ee024bd2c6c980c6d3899e213f0925fa0ef92a345616352; tuning receipt SHA-256 12e10379b3df1624b5ee0ef066b3d6d1d8cdf52524221a7fa4d68fd8b9cf11d3.
- The Global-mass train-only Stage 1 receipt is /Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_tokenizer_stage1_v1/train_only_clean_04/stage1_train_receipt.json, SHA-256 363207b990c797f827fb6b8a1ae3d3529329e0689ccfe6f35c807cb1af818f28. It records 219,260 source documents, 297 excluded current sidecar matches, 218,963 eligible documents, 897,138,352 eligible bytes, and 212,912,584 Global-mass student ordinary tokens. Its input-manifest SHA is ba72a6f2d70f470b95addc5735a9cd01672459865c94367f841fc865ad90fa36, exclusion-sidecar SHA is 42ac65bdbd444d57d342c11f24d268f2ec8d433782972ca74cd8b95bf67b4eef, and Q16 re-encode-manifest SHA is 206db2a19898166b1843d90fbd07b2091a9c46c1212f545dbfc3d83a3b2543f2.

These are membership and tokenizer-measurement receipts, not trainer-ready token shards. /Volumes/NVM/Tensor64-Data/q16_root_20261024/trainer_dir_16k/STAGING.json still pins tokenizer SHA 69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a. Its val.bin has that same old-tokenizer lineage. The Stage 1 receipt does not replace the missing Global-mass train/validation shards and fresh replay manifest. The existing Stage 2 vocab-swap initializer does use the Global-mass SHA: manifest /Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_tokenizer_stage2_v1/global_mass_16k_v1/manifest.json, SHA-256 507268eb34cfa9e6a833d87b3c98e335dd4e6d93eb82737117125770d7c38f41. It confirms 16,382 exact teacher rows; initializer bytes are 176,161,040 with SHA-256 4ff728d9afb7844247b720cbc756981dc25d6fd3cfe0904a8473f09fe80fdee9. That initializer is not a training-data export.

## Proposed CE-only control

**Candidate geometry:** Arch A, CDB3-MoE + Engram v2: G5 × P2 × R2, shared FFN 704 plus ten routed FFN-640 experts per block, top-1, Engram v2, with head_rank=128 and head_tied_input=false. The design JSON SHA-256 is e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92; the normalized runtime-override SHA-256 is 8a43c844d650e01d52db1fae9021c23bbf59eb8661379c1dab88aafa0629b038. Arch A is the selected family’s training instantiation, not a proven N64-fit geometry.

**Trainer:** experiments/t64_quality/train_t64cs.py, commit 6813b0d8, SHA-256 ce6a78679a129d4a14f8fb6a542758561c32daf8d365936ac0b876c01fb34b98. The file is unchanged at HEAD 29591ff966c79b282feeae69074333a5d593fd60. The control omits --kd-cache.

**Proposed matched run settings:** seeds 1996, 1997, and 2027; 1,526 updates; batch 32; sequence length 256; gradient accumulation 16; 131,072 positions per update; AdamW at 0.002; WSD with 0.1 cooldown and 0.1 minimum-LR fraction; 100 warmup updates; weight decay 0.1; QAT onset 0.20 with 4-bit fake quantization; compile model; static MoE dispatch; finite guard abort; no persona evaluation. Carry pause-file and checkpoint-generation settings from the draft. These remain proposed settings until owner selection; later KD partners must match all settings, initialization, replay and membership.

The proposed budget is ANALYTIC 200,015,872 positions per seed (1,526 × 131,072), or 600,047,616 across three sequential seeds. At the train-only measured average of 4.213646 bytes per non-special token, this corresponds to ANALYTIC approximately 842,796,167 source bytes per seed. The measured Global-mass stream contains 212,912,584 ordinary tokens, so its count exceeds the proposed per-seed budget without document oversampling. Confirm exact usable positions after materializing the new replay.

The QAT schedule and storage ABI are not frozen. The proposal uses an 8×64 signed-INT4 tile plus a two-byte big-endian FP16 scale (258 stored bytes); the RSP path uses Q0.15 scale arithmetic and Q6 flooring. A byte-exact FP16-to-Q0.15 bridge, packed-path parity, and explicit zero/tiny-tile behavior remain unresolved. The 100-step warmup and 0.20 QAT onset are hypotheses, not measured optima. Do not start the proposed CE+QAT run until these checks and the owner selection are complete.

HOST CPU component fixtures pass in the existing NVM training environment: `test_export_fixed_scales_v1` (5 tests; FP16/Q0.15 metadata, pack/decode, bounds, and small-model logit parity), `test_sol5_fixed_product_v1` (7 tests; independent RSP Q0.15 multiply/floor arithmetic), and `test_export_real_G3_group_int4_v1` (5 tests; G3 FP16 tile bytes and decode). These exercise separate components; they do not compose stored FP16 scales through the Q0.15 bridge and Q6 arithmetic, and do not resolve all-zero/tiny tile representation or full student packed-path parity. The initial system-Python test invocation stopped before collection because that interpreter has no PyTorch; all three suites passed using `/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python` at nice 10 with four thread limits. No package was installed and no GPU or MPS path was used.

## Evaluation and 4090 resource envelope

The fixed pilot evaluation is the Stage A request SHA-256 d0dd26ee001d036ae43f620888852c3f082fb4f47e673b150d218126a1d75e2d: 64 documents, 391 windows, 85,693 positions and 372,587 UTF-8 bytes. HOST BF16 reference and paired result: /Volumes/NVM/Research/teacher-quant-frontier-20261027/stagea-score/fullpanel-bf16-attempt03/RESULT.md. Full and currently-unflagged panels match because zero windows are flagged; retain UNCLEAN / owner-accepted residual risk. This panel is pilot evaluation only. Final confirmation and lockbox membership remain unresolved and are not claimed by this packet.

**N64 estimates:** SIM-TICK, EXTRAPOLATED for a separate five-group dense calibration predicts 824.6–827.1 ms/token for a 16K rank-128 head; it is not the Arch A model. The current Arch A additive resource matrix is ANALYTIC: all eight cells exceed the 7,597,480-byte strict RDRAM tier. Its nearest cell (context 128, streamed head, half expert staging) is 7,618,456 bytes, 20,976 bytes over before unresolved allocations. No exact Arch A Tick timing exists; the nearby 956.385 ms/token figure is an extrapolated A2 + SD8 stand-in, not a measurement of Arch A. Do not claim N64 fit or 1 token/s from these values.

**4090 training estimate:** Arch A has 932,138,496 trainable parameters. A conventional full-FP32 parameter + gradient + two Adam-moment accounting is ANALYTIC 14,914,215,936 bytes (13.89 GiB), before activations, CUDA workspaces, routing buffers, and checkpoint copies. The operational peak cap is 21,504 MiB per 4090. This lower bound is not a fit prediction. No same-Arch-A training peak or throughput has been measured, so full-seed wall time is UNMEASURED; inference benchmark rates do not supply a valid training-time estimate.

## Owner selection and bounded next work

Route these two single-choice questions before rebuilding data or scheduling GPU work. Both selectors use multiSelect=true so the respondent can mark an answer and the final human-response box. Free-text Other is available.

1. Which tokenizer should this CE-only control use?
   - Global-mass 16K, SHA b6f63c50… (recommended)
   - Reference-1888, SHA 1888c859…
   - Merge-closed, SHA edf7703a…
   - A human is answering this (tick me)
2. Approve the proposed Arch A/rank-128 CE+QAT control with seeds 1996/1997/2027 and 200,015,872 positions per seed for preparation and a later bounded 4090 profile after the listed readiness gates?
   - Approve preparation and the bounded profile only (recommended; this is not authorization for a full training run)
   - Revise or defer (free text)
   - A human is answering this (tick me)

After selection, the bounded preparation is to re-tokenize the existing train/validation memberships from text using the selected tokenizer, emit fresh 16K trainer shards and per-seed window-replay records, and verify the manifest and hashes. Keep validation and all evaluation memberships out of training; exclude known exact matches and report the unresolved legacy hits as UNCLEAN. Then qualify the packed QAT arithmetic with CPU fixtures. Only after those are frozen, use one 4090 for a bounded optimizer-step memory and throughput profile under the 21,504 MiB cap; stop on cap breach and report the measured peak and token rate before estimating three-seed runtime or starting the full pilot. Coordinate the routine WRX window then. No Dory work is included.

## Evidence sources

- Current train-only receipt and tokenizer candidate: the clean04 Stage 1 receipt and Global-mass tokenizer listed above.
- Current slice status: missions/lightning-teacher-match/slices/02-tokenizer-match/PROGRESS.md and missions/lightning-teacher-match/slices/03-student-iterations/SPEC.md.
- Historical detailed proposal: lightning16k_freeze_packet_draft_v1.md.
- Current fixed pilot panel: the full-panel BF16 attempt03 result listed above.
