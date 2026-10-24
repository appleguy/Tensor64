# Q16 trial pre-registration, DRAFT v1 (t64-codesign, 2026-10-24 PDT) - NOT FROZEN, no GPU run authorized

Merges the ChatGPT KD packet (zd 20261024-092915-3251) and head packet (zd 20261024-092928-97bb) per the review `2026-10-24_q16_head16k_prereg_review_v1.md`. Owner decision already made: design target is Qwen-mix 16K with 12K then 8K fallback; 8K stays the shipping size until a factorised-head quality test exists (A34). Labels: everything below is a PROPOSAL; quality numbers are HOST once measured; speed claims need Tick (SIM) and console (MEAS-PHYS) separately.

## Fixed (verified inputs)
- Tokenizer `t64_qwen_mix_16384.tokenizer.json`, SHA256 69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a; EOS 0, PAD 1, byte fallback 2..257.
- Heldout: 1,024 documents, candidate SHA a151d87af9cdc0ca5004bb6a285b8b0daa15f1b8f550f05e961aded7af4d538b; scorer plan SHA c1256290e89cad8c88856d6fce9741562482bbcafbcc08aff7395863357e233a, policy `Q16_BPB_256_CHUNK_RESET_EOS0_BOS_NO_EOS_TARGET_v1`. Metric = bits per original UTF-8 byte (cross-tokenizer comparable).
- Geometry from the head packet: width 512, context 256, rank 128, V 16,384; trunk 12-18 M parameters.

## Decisions I propose (replace the two packets' conflicting values)
| item | KD packet | head packet | proposed |
|---|---|---|---|
| model seeds | 1996, 1997 | 42, 1337 | 1996, 1997 |
| exposure unit | 64 x 131,072 labelled positions | 20/80/200 M original bytes | bytes for every cross-arm comparison; positions only as the KD screen's internal step count |
| heldout and scorer | exact-once plan above | "same heldout documents", own bootstrap | exact-once plan above; paired bootstrap by document, 10,000 draws, strata kept |
| arms | C0 K0 C1 K1 E0 C2 K2 A0 P0 | A2 A3 A9 + matched 8K anchor A0' | two stages below |

## Stages (each gate is pass/fail/inconclusive on upper paired CI, nothing selected by favourable seed)
0. Blocking, t64-training: Q16-ROOT/SELECT/EXPORT with a new create-only root and a selected-document SHA receipt; run `q16_disjointness_gate.py` on the real export; sealed tiny-checkpoint scorer parity (batched vs scalar log-probs, tolerance measured then frozen). Without this no arm below is launchable.
1. Head screen (CE only, no KD): A2 dense tied 16K, A3 tied rank-128, A9 separate-input rank-128, A0' matched frozen-8K anchor with identical exposure. Gates from the head packet as proposed: A3/A9 vs A2 upper CI <= +0.010 BPB, vs A0' <= +0.005, assistant and factual strata <= +0.015, knowledge and instruction-following regressions <= 2.0 points. A9 is the default first hardware implementation; A3 deploys only if non-inferior.
2. KD screen on the stage-1 winner head: C0 vs K0 (primary), then C1/K1 for the Engram interaction; E0, C2/K2, A0, P0 stay optional behind the primary result.
3. Physical, separate from quality: input-row DMA probe and head timing on the console (hardware lane, MEAS-PHYS), then a Tick v3 head16k sidecar only if stage 1 passes.

## Open before freezing (mine unless noted)
- Which exposure cap is stage 1 (head packet: 20M screen, 80M, 200M)? Needs t64-training's measured throughput once admitted; no ETA from me.
- GPU order between stage 1 and the existing Q9B/A2 queue: wrx-lead admission.
- Whether the A0' anchor can reuse existing 8K runs (provenance must match exposure) or must be retrained.
- Owner-level choice, if any: only the head ABI at deployment; everything above is science design I own.
