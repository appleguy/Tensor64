# WRX measurement protocol

This is an execution protocol for wrx-lead. It records no WRX measurement. Label every result `HOST` with exact hardware, llama.cpp build, CUDA route, model SHA and scoring command; keep estimates `ANALYTIC` or `HYPOTHESIS`. Use the MTP-free recipe and exact tensor map in `QUANT_LADDER.md`; the stock b11846 loader skips MTP by default, so MTP omission is a disk-size choice unless the custom scorer proves it overrides `load_mtp`.

## First admitted teacher-GPU measurements, strict order

1. **Fit and quant fidelity.** Use the already-requested flat IQ4_NL/no-imatrix probe as structural preflight, then qualify MTP-free H-NL4-PROTECT (ROOM only if fit requires it). Compare candidate quant to BF16 on the fixed Stage A panel, record actual type histogram, peak/free memory and per-row native gold NLL/BPB/KL. Stop before projection work if the candidate exceeds the 21,504 MiB gate, has a runtime/type failure, or exceeds the 0.010 BPB deterioration screen.
2. **Full projection, alignment and target fidelity.** Only after phase 1 passes, freeze separate representative byte windows disjoint from Stage A, imatrix/calibration and confirmation panels. Run the canonical teacher tokenizer path and request `-FullQPath` for these bounded windows. Audit full projected q, M/Z, shared byte-end alignment, targets, EOS/special mass, q(gold), retained S_k/residual R_k, native gold NLL and replay closure. Do not estimate full-mix target quality from token identity or one domain.
3. **End-to-end economics and ALM gradient ratios.** Only after phase 2 passes, run a bounded native-forward → scatter/projection → selected-k packing → disk → trainer-replay route. Record actual teacher rows/s, student attempted/valid positions/s, disk throughput, peak VRAM and buffer/host state. On the fixed 32 train-only microbatches from the proposal, measure P-vs-ALM gradient norm ratios, cosine and zero-gradient rate without optimizer updates; freeze the receipt before validation. Do not extrapolate teacher-hours or storage from another model's rate.

The phase order is an admission sequence, not evidence that any phase has run. A failure stops the later teacher-GPU phase until the cause is resolved.

## Fixed evaluation

- Use the same BF16 reference and each candidate GGUF on the exact 64-document Stage A panel in `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/supervl_base_64doc_panel_proposal.json`, matched to `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB2/stageA_clean/manifest.jsonl`.
- Score canonical Lightning-tokenizer rows in non-overlapping 1,024-byte windows, preserving identical byte spans and document boundaries across files. Pin the tokenizer SHA and every document SHA in the receipt. Do not substitute Stage B or the imatrix sample for the confirmation panel.
- Run BF16 on the admitted WRX CPU path if necessary. Candidate quant scoring uses the same b11846 executable, prompt IDs, evaluation windows and math route, except for the model file. Record the CPU/GPU route per measurement.

## Quality metrics

1. Compute per-document NLL in nats and bits per byte over the same UTF-8 bytes. Report paired per-document `candidate BPB - BF16 BPB`, pooled BPB and a document-bootstrap 95% interval. The quality gate is absolute deterioration `<= 0.010 BPB`; report the confidence interval separately.
2. For every canonical native row, compute full-vocabulary `KL(p_BF16 || p_quant)` from both full softmax distributions. Aggregate per window and per document; include mean, median, p95, maximum and domain/source breakdown. Use double-precision log-sum-exp for the reference calculation.
3. Record native teacher NLL for cache gold IDs and compare a sample against the separate `teacher_nll_reference` pass; tolerance is `1e-4` nats. Do not reconstruct full P1 mass from top-k IDs.
4. For P1 rows record mapped-mass quantiles including p05, exact-16K mass, EOS/control mass, dropped-mass reasons and top-32/top-64/top-128 retained mass. Report aligned-row coverage separately from tokenization coverage.
5. For the training-only imatrix stream, report cumulative native-token checkpoints every 65,536 positions through 1,048,576 and the routed activation count for all 2,944 main `(layer, expert)` cells at every checkpoint. Complete minimum coverage requires at least 128 activations in every cell. Otherwise label `IMATRIX-COVERAGE-INCOMPLETE`; do not use Stage A/B or panel data as calibration.

## Full projection and width-selection diagnostics

- For every aligned row, the `.q32` file stores the full 16,384-element fp32 conditional `q` vector in row-major `T64QF001` format. The sidecar stores raw projectable mass `M`, distinct exact 16K-subset mass `Z`, conditional retained `S_k` and residual `R_k=1-S_k` for k=32/64/128, native EOS/special mass, projected `q(gold_student_id)`, and the native teacher gold-token log-probability as a separate quantity.
- Planning reference only: the 64-document panel has 85,418/99,879 aligned student-token ends (85.5215% aligned; **14.4785% unaligned**, rounded to 14.48%). This panel figure is not a full-mix estimate; measure row coverage by sampled window and domain. Source: [Lightning teacher-match plan](../../../docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md).
- Run `python3 verify_gold_nll.py CACHE.jsonl REFERENCE.jsonl --full-q Q.q32 --cache CACHE.t64` with the separate `teacher_nll_reference` output. It checks full-fp32 q closure and q(gold) after disk readback, recomputes S/R from full q, checks M/Z/drop accounting and special-mass accounting, confirms cached top-k IDs/tail against full q, compares each stored fp16 log-probability to `log(q[id])` within `max(1e-5, abs(log(q[id]))/1024)` nats, checks fp16 payload closure after replay, and verifies native gold NLL agreement. `--cache` requires `--full-q`. Full logits remain transient in the writer.
- Freeze the proposal's width-selection criteria before the first phase-2 row: compute residual-bucket information deficit `R_k * KL(q_tail || p_tail)` from the full q and fixed student predictions, for uniform, initialized-C and one fixed partial-training-C reference. Report row mean/p95/p99 and byte-weighted BPB equivalent, plus full-vs-cache gradient cosine, normalized L2, tail TV and closure. The proposal's thresholds are hypotheses: mean byte-weighted deficit `<=0.001 BPB` for each reference, minimum gradient cosine `>=0.995`, maximum relative L2 `<=0.05`, p95 `R_k<=0.10`, p99 `R_k<=0.30`, with correctness and closure passing. Choose the smallest qualifying K among 32/64/128; if none qualifies, do not silently accept 128—revisit variable-K/full-target storage or the target.

## REPAIR3 pre-confirmation selection

- Use a calibration set disjoint from imatrix text and confirmation panels, balanced over five domains and ordered by SHA-256 of source ID. Start at 32,768 native positions; double to 65,536, 131,072, then 262,144 if any expert cell has fewer than 32 routes. If the minimum still fails, record `NO_REPAIR_SELECTION` and stop.
- Replay fixed BF16 inputs and router decisions for each of the 23 main MoE layers. Compare routed up/down contributions before residual addition for BF16, IQ4_NL and Q5_0, with all other paths held BF16. Accumulate the stated `r_l` formula in `QUANT_LADDER.md` using FP64 and deterministic finite-only reduction.
- Select the three largest strictly positive scores; scores within `1e-12` tie by smaller original layer ID. Abort on non-finite values; if fewer than three scores are positive, record `NO_REPAIR3`. Freeze IDs, scores, seed, input/token hashes and code revision before confirmation scoring. Treat this as a local error proxy, not a guarantee of BPB improvement.

## Production cache throughput and size

- Run the WRX writer on the real P1 request stream with `K=32` and the candidate's admitted CUDA route. The production path must include full-logit normalization, P1 scatter-add, deterministic top-k, fp16 packing and sidecar writes.
- The writer performs one untimed request warm-up and clears the model sequence state before timing the stream. Its prompt tokens/s and rows/s exclude model load and warm-up, but include forwarding, full softmax, projection, packing and output writes.
- Report model prompt tokens/s, canonical cache rows/s, output bytes/s, total cache bytes and `4*K+3` bytes per row. Keep request decode time, forward time and projection/write time separate when available.
- Run K=64 only when diagnostic storage is useful; it is 259 payload bytes per position. K=32 is 131 bytes. Do not include the 64-byte file header or sidecar bytes in the per-position payload figure.
- Treat K as a runtime parameter. The payload contains `K` uint16 IDs, `K` fp16 conditional log-probabilities, one fp16 conditional tail and one valid byte. The writer uses full logits transiently; top-k logits cannot reconstruct full P1 mass. Preserve absolute retained mass at K32/K64 and K128 when cheap, mapped mass before renormalization, exact 16K-subset mass, EOS/control mass, row drop reasons, per-row teacher gold-token log-probability and the teacher boundary-token probability for each canonical native row.

## Long-context state diagnostic

The short Stage A windows do not exercise recurrent drift. Separately compare BF16 and candidate on continuous 1,024-, 4,096- and 16,384-native-token streams, with identical BOS/reset and chunking. Record actual llama.cpp SSM/conv state types and buffer sizes, state drift/saturation/non-finite counts, chunked-versus-single-prefill equivalence, and early/middle/late NLL/KL, router overlap and projected cache-mass metrics. Keep this diagnostic separate from short-window admission quality; do not change the scoring context policy mid-run.

## Peak memory and stop rules

- The available 4090 budget is 23,040 MiB and reserve is 1,536 MiB; stop/fail the candidate if observed peak exceeds **21,504 MiB** or free memory falls below the reserve. Record model-buffer bytes, compute-buffer bytes, process/device peak and minimum free MiB.
- Stop on NaN/Inf logits or NLL, missing/duplicated tensor names, unreviewed quantizer fallback, runtime/kernel error, device reset, WHEA increase or the existing bus `0x70` error. Preserve the failed run log and receipt.
- Do not run a long cache job after a failed fit/quality probe. Only wrx-lead controls GPU admission, device scheduling and any 3090 GLM-offline window.

## Required run receipt fields

Record candidate name, model and imatrix SHA-256, private imatrix receipt SHA-256, native teacher positions processed, per-checkpoint counts for all 2,944 cells, quantizer command and revision, GGUF bytes/type histogram, zero-MTP verification, scorer `load_mtp` setting, tokenizer/P1/request hashes, 64 document hashes, window byte count, model route, cache K, quality metrics, throughput, peak/free memory, WHEA/error delta, stop/pass result, and every deviation from this protocol. For REPAIR3 also record the disjoint calibration manifest/hash, selected layer IDs/scores and freeze revision.
