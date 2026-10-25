# Soft-label cache audit: P1 top-k, tail objective and quantization

**Scope and evidence, 2026-10-24.** This is a CPU/NumPy worktree-only audit. Run:
`/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python experiments/teacher_transfer_v1/soft_label_cache_audit.py audit --sample-npz /Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/cache_writer_20261023/sentinel_q9b_wrx_20261023/sentinel.npz --out /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-163246-d47e/audit.json`
Raw 240-combination result outside the repository: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-163246-d47e/audit-turn2.json`. No private logits, prompt bytes or cache rows are copied to Git. **HOST-MEASURED** means statistics computed from saved projected Qwen3.5-9B-Base sentinel outputs, not newly queried teacher inference. **SYNTHETIC** means deterministic NumPy teacher distributions, NOT real teacher evidence or a student quality win. Host sentinel provenance: `cache_writer_20261023/sentinel_q9b_wrx_20261023/sentinel.npz`, 6,476 aligned projected top-32 student-ID rows from the read-only WRX sentinel (2026-10-23), associated `sentinel.meta.json` and `GATE0_RECEIPT_Q9B_20261023.md`. This is *not* a representative sample of all v3 teachers/domains.

## Decision

**Pre-register as a HYPOTHESIS, not an admitted production writer:** k=64 **after full-vocabulary P1 scatter**, `uint16` **student** token IDs (when vocab <=65,536), `fp16` **natural-log conditional projectable probabilities**, `float32` `projectable_mass` M and `float32` conditional residual `tail`; explicit `student:p1:<pinned-map-sha>` identity. Train initially with the **single residual bucket** loss `-sum_{top} p_i log(s_i) - tail log(sum_{outside} s_i)`; use *full-precision* top-k tail as an independent closure/integrity diagnostic. Test k=32 and k=128 on identical rows and multiple student seeds. Never treat the residual as uniform teacher probability without a separately named ablation. The bucket's gradient-equivalent dense tail is allocated to current student complement probabilities; it is **not a claim about the teacher's omitted distribution**. Continue to preserve raw absolute excluded mass `1-M` separately. For v3, do not KL-match unprojected numeric teacher IDs to student IDs.

**Sensitivity interval, not a confidence interval:** synthetic calibrated k64 retained conditional mass is **0.7981 / 0.9708 / 0.9995** across low/median/high top32 strata; full synthetic k64 bucket TV vs true P1 conditional target spans **0.00052 to 0.15194**, and k64 bucket surrogate KL spans **0.00249 to 0.54710 nats**. Actual k64 mass, entropy, tail allocation and confidence intervals remain **UNKNOWN**. The sentinel's observed top32 p10/median/p90 (0.73876/0.95062/0.99848) are distribution quantiles from 6,476 correlated rows, **not 90% statistical confidence bounds**. k64 is a budgeted *trial* and not qualified by an arbitrary median top32 threshold.

## HOST-MEASURED, existing Qwen3.5-9B-Base top32 sentinel

6,476 rows. Conditional top32 mass mean 0.90485; p10/median/p90 **0.73876 / 0.95062 / 0.99848**. Projectable M p10/median/p90 approximately **0.999986 / 0.999999 / 1.000000**; minimum M approximately **0.980961**. The top16 conditional mass **can** be reconstructed from the sorted top32. Its p10/median/p90 are **0.64158 / 0.91581 / 0.99729**, versus top32 **0.73876 / 0.95062 / 0.99848**. In early student positions 0-31 (833 rows), top32 median/p10 are **0.85764 / 0.61908**, versus 32-127 (2,442 rows) **0.95480 / 0.75881** and 128+ (3,201 rows) **0.95978 / 0.77384**. These are HOST-MEASURED stored-P1-row mass figures, not independent corpus sampling. The *omitted* tail probabilities/IDs are absent; full-vocab teacher entropy, KL, student-gradient fidelity and real k64/k128 results cannot be reconstructed from this cache. Precision checks below compare quantization *only of stored top32 values* against existing float32 rows; p90 metrics are per-row maximum top-ID absolute errors and per-row closure errors, not actual full-distribution KL.

| Stored-value encoding | p50 max ID prob error | p90 max ID prob error | p90 top-sum + tail closure error |
|---|---:|---:|---:|
| fp16 of log p | 0.000064 | 0.000110 | 0.000172 |
| bf16 of log p | 0.000515 | 0.000878 | 0.001361 |
| int8 fixed linear p in [0,1] (256 levels) | 0.001905 | 0.001954 | 0.015431 |
| int8 per-row affine log p | 0.000589 | 0.001825 | 0.002183 |
| uint8 per-row max-scaled p | 0.000794 | 0.001573 | 0.009282 |

Quantization arithmetic is NumPy CPU, not an existing cache writer or actual packed-IO benchmark. Linear int8 now uses all 256 codes (signed byte with an offset of -128), not a half-range 128-code strawman; int8 log simulates two actually rounded fp32 per-row endpoints; uint8 row simulates a rounded fp32 scale. The observed errors favor fp16; alternative bitpacking and calibration could change that comparison.

## SYNTHETIC, fp16 log p, single residual bucket

Full teacher distribution has **8,192 student destinations** plus 16 extra collision teacher IDs and 16 excluded IDs. Full P1 scatter precedes top-k; all three synthetic families use M=0.9999 by *design*, not a claim about actual rows. Zipf exponents calibrated *only* to the three observed k32 coverage quantiles are ~1.294 / 1.749 / 2.648. Full synthetic entropy is ~4.256 / 2.191 / 0.897 nats. **Real tail shape and real entropy could be very different for the same k32 mass**.

| Family | k | Top-k mass | TV | Surrogate KL (nats) | Signed KD CE gap (nats) | Worst gradient cosine |
|---|---:|---:|---:|---:|---:|---:|
| Low mass | 16 | .6671 | .2685 | 1.1090 | -3.3415 | .98299 |
| Low mass | 32 | .7388 | .2045 | .8187 | -2.6813 | .99195 |
| Low mass | 64 | .7981 | .1519 | .5471 | -2.0658 | .99632 |
| Low mass | 128 | .8469 | .1106 | .3694 | -1.5755 | .99840 |
| Median | 16 | .9174 | .0752 | .4421 | -.8817 | .99477 |
| Median | 32 | .9506 | .0438 | .2235 | -.5174 | .99861 |
| Median | 64 | .9708 | .0250 | .1087 | -.3006 | .99968 |
| Median | 128 | .9829 | .0140 | .0544 | -.1769 | .99993 |
| High mass | 16 | .9954 | .0046 | .0299 | -.0481 | .99994 |
| High mass | 32 | .9985 | .0015 | .0086 | -.0156 | ~1.000 |
| High mass | 64 | .9995 | .0005 | .0025 | -.0051 | ~1.000 |
| High mass | 128 | .9998 | .0002 | .0007 | -.0017 | ~1.000 |

The **signed CE gap** is cached KD loss (using the **stored** fp32 tail, not a recomputed `1 - quantized_top_sum`) minus exact `-p·log(s)` at the same fixed student predictor; a negative value is not an improvement in accuracy or training loss. Cosines are the minimum of three fixed student probes (seeded random, uniform, 90% teacher + 10% uniform), against the *exact P1 student-space logit gradient*. Even high cosines can coexist with large tail TV or calibration error. Bucket KL is `KL(p || q_s/Σq_s)` against a **normalized diagnostic gradient-equivalent** distribution `q_s` dependent on the student softmax, **not a KL between two fixed teacher distributions**. Actual decoded gradient uses `(Σq_s)*student_softmax - q_s` so fp16/int8 closure error affects fidelity rather than disappearing through silent renormalization.

### SYNTHETIC tail-mode comparison, median family, k64/fp16

| Tail mode | TV | KL to gradient-equivalent target | What objective actually means |
|---|---:|---:|---|
| Drop | .02940 augmented-sink TV | Undefined (subprobability) | Missing mass discarded, gradient has wrong total weight |
| Uniform residual | .02301 | .07222 | *Assumes* teacher's omitted mass uniform; no evidence supports that assumption |
| Single residual bucket | .02500 | .10871 | Train against teacher top IDs plus student's total complement probability |
| Renormalised top-k | .02924 | **Infinity** | Exact teacher has nonzero omitted support; zero target support there |

A 'drop' row is evaluated as a subnormalized objective and with a missing-mass sink for its TV. Renormalized support-truncated targets have infinite forward KL when true teacher tail is nonzero. Bucket reconstruction is loss-gradient equivalent only at the selected student predictor.

## Bytes/position and uncompressed projected totals

**Fixed record core only**, assuming student IDs uint16, quantized values + float32 conditional tail + float32 M; fp16/bf16 2 B/value, int8 1 B/value, int8-log extra 8 B/row, uint8-row extra 4 B/row. **Exclude** offsets, context IDs/hashes, alignment masks, checksums, shard/index headers, transport/compression and retries. All sizes decimal.

| k | fp16 / bf16 B, 41.6M GB, 650M GB | int8-log B, 41.6M GB, 650M GB | uint8-row B, 41.6M GB, 650M GB |
|---|---|---|---|
| 16 | 72; 3.00; 46.80 | 64; 2.66; 41.60 | 60; 2.50; 39.00 |
| 32 | 136; 5.66; 88.40 | 112; 4.66; 72.80 | 108; 4.49; 70.20 |
| 64 | 264; 10.98; 171.60 | 208; 8.65; 135.20 | 204; 8.49; 132.60 |
| 128 | 520; 21.63; 338.00 | 400; 16.64; 260.00 | 396; 16.47; 257.40 |

For k64/fp16 compared with k32/fp16, the additional core storage is **5.3248 GB** at 41.6M and **83.2 GB** at 650M. A teacher-vocab cache requiring uint32 IDs instead costs more and is **not** an acceptable substitute for projected student IDs.

## Verifier / reproducibility

`soft_label_cache_audit.py verify record.npz --space student:p1:<pinned-map-sha> [--closure-tol 0.001 --max-top-error 0.002 --max-tv 0.05]`
loads safe NPZ arrays (`ids,values,tail,projectable_mass,reference,student_probs,space,mode,quant`), optionally `teacher_probs,projection`, and exits **nonzero** for ID-space mismatch, invalid IDs/duplicates, malformed M/tail, top-k reference error, decoded closure error or TV over tolerance. The `reference` is an **independent full projected student-space probability row**. With the optional full teacher probabilities and teacher-ID to student-ID P1 map, the verifier also checks `projectable_mass` M and full scatter/reference identity; without these, M is **range-checked only** and not empirically verified. Having only cached top32 values is NOT enough to validate full KL/TV. The default TV tolerance is a deliberately strict diagnostic, **not a validated student-learning acceptance gate**; the low-tail k64 synthetic family fails it. For production, use a held-out reference row and freeze explicit quant/precision/quality budgets by domain. CLI tests include rejection of mismatched-ID KL and a finite-difference check of bucket loss gradients.

## UNKNOWN and work to confirm

1. **UNKNOWN**: real high-precision FULL teacher next-token probabilities, per-position entropy, tail concentration and actual k64/128 mass on *canonical-conditioned* and correctly byte-aligned v3 data. A top32-only sentinel cannot supply these; real teacher response tails can differ radically despite the same k32 coverage. Obtain pinned model SHA, tokenizer SHA, P1 SHA, corpus/position strata, float32-or-better reference output and independent full-softmax rows on a stratified disjoint held-out subset. Compute doc-cluster bootstrap uncertainty, not naive per-position iid intervals.
2. **UNKNOWN**: excluded teacher absolute probability mass by domain/model, and projectable M distribution for new Gemma/Nemotron and 16K tokenizers; the host Qwen9 sentinel is only one route. Special/EOS policy and P1 collision mapping remain model specific. Confirm full projection **before** selecting k, never relabel teacher topk as student topk.
3. **UNKNOWN**: whether synthetic Zipf tails approximate real tail curves; no empirical entropy fit was possible. Compare empirical k curves with multiple families including flat/bimodal and adversarial mass collisions; report >k support, tail entropy, worst strata, and conditional on alignment and labels.
4. **UNKNOWN**: real BF16/fp16/int8 and student-gradient fidelity under representative **actual student logits** and training temperature, including near-teacher and strongly miscalibrated student rows. These are CPU rounding experiments, not measured model-quantization drift. Check teacher weight/head quantization independently.
5. **UNKNOWN**: KD student loss/quality versus GPU-hour and storage/IO throughput with fixed domains, seeds and data; optimize total teacher-cache+training+QA hours, not coverage as a proxy. Include k32/k64/k128, fp16/bf16 and log-int8 controls, bucket versus uniform versus renormalized loss, coupled to CE-only fresh control.
6. **UNKNOWN**: actual runtime cache byte layout, per-shard integrity overhead and compression. This audit does not alter frozen cache writer, replay packets, alignment maps or trainer and cannot declare a v3 format integrated. Existing `t64_cache_hf.py` top32 float32 payload semantics and historical `kd_cache_v1.py` top32 fp16 remain unchanged.
7. **Workflow exception:** `scripts/check_upstream_main_only.sh` returns `no live lease; branch=` for the explicitly owner-assigned **locked detached-HEAD worktree**. No branch/tag/push or canonical-checkout edits were made. t64-codesign must review/adopt this detached-HEAD diff.

**Turn-2 verification (final working-tree code):** `python3 -m pytest experiments/teacher_transfer_v1/tests --basetemp=/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-163246-d47e/pytest-turn2-final` using the repository's pinned Python environment: **122 passed, 1 pre-existing PyTorch warning, exit 0, 90.31 s**; see `pytest-turn2-final.log` in the task state directory. Focused audit suite: **20 passed**. Verifier CLI now prints strict JSON `"INF"` for structurally valid infinite-KL support truncation. No pre-existing test was modified.

## Turn-3 adversarial tail identifiability audit

**HOST-MEASURED INPUT, BOUNDED OUTPUT (not k64/k128 measurement):** Given a sorted projected top32 row `q_1..q_32`, its measured residual `T`, and student width `V=8192`, the possible top-k conditional mass for k>=32 is bounded by
`S32 + (k-32)*T/(V-32) <= S_k <= S32 + min(T, (k-32)*q_32)`, clipped to the probability simplex for stored float32 closure drift. Both extremes are constructive: spread the unseen mass flat across V-32 bins for the lower edge; pack it from the first remaining rank at the last observed top32 probability for the upper edge. These bounds require only sorted top32 + residual; **they do not assume Zipf or any student model**.

| Bound across 6,476 sentinel rows | lower p10 / p50 / p90 | upper p10 / p50 / p90 | median rowwise uncertainty width | largest rowwise width |
|---|---|---|---:|---:|
| k64 **BOUNDED** | .73978 / .95081 / .99849 | .86992 / .98964 / ~1.00000 | .03571 | .26949 |
| k128 **BOUNDED** | .74183 / .95120 / .99850 | ~1.00000 / ~1.00000 / 1.00000 | .04844 | .58012 |

The quantiles of lower/upper bounds are computed **separately**, not interpreted as paired confidence intervals. The rowwise uncertainty width is upper minus lower, then summarized. The ~1.0 k128 upper bounds are largely vacuous. Thus **top32 alone does not qualify k64** even when median coverage is high.

**SYNTHETIC-TAIL-COMPLETION:** For one existing host row selected near each of the observed top32 p10/median/p90, preserve all 32 stored probabilities exactly (up to existing float32 closure) and fill only the unseen student bins with (a) uniform/flat, (b) capped rank-1 Zipf, or (c) frontloaded/maximally concentrated tail. The resulting **27 synthetic** k32/64/128 bucket comparisons are in `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-163246-d47e/audit-turn3.json`. On the selected **median-top32 host row**, simulated k64 retention under flat / capped-Zipf / frontloaded omitted tails is **.95084 / .96559 / .97722**, with fp16 residual-bucket TV **.02796 / .02420 / .02284**. These numbers are **not actual k64 teacher probabilities**. They demonstrate non-identifiability using the same observed head. No private row arrays, IDs, or logits enter Git.

**Turn-3 gate:** Keep **k64/fp16/residual bucket** as a *preregistered ablation hypothesis*, not a confirmed default. Require a pinned, canonically conditioned, full-softmax and P1-projected stratified reference (domain, student position, entropy, held-out documents) and paired k32/64/128 student results before v3 writer adoption. The lack of representative real teacher tails and measurable student utility **remains UNKNOWN**, not a license to extrapolate from the sentinel.

**Turn-3 final verification:** `python3 -m pytest experiments/teacher_transfer_v1/tests --basetemp=/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-163246-d47e/pytest-turn3-full` using pinned Mac Python: **124 passed, 1 pre-existing PyTorch warning, 100.75 seconds, exit 0**. The focused audit suite passed **22 tests**; `audit-turn3.json` contains 240 SYNTHETIC matrix rows, 27 SYNTHETIC-TAIL-COMPLETION rows, and BOUNDED k64/k128 evidence from the 6,476-row HOST-MEASURED top32 sentinel. No existing tests, private data, writer or frozen packet was changed.

**Lead handoff:** t64-codesign reviews the audit math, strict ID spaces, synthetic-only claims, and verifier before integration; t64-training preregisters k64/fp16+bucketing as a hypothesis in v3, schedules paired k32/k128 checks after full-logit reference sampling and alignment, and implements actual writer/schema only after those measurements. **No GPU/SC64/private writes/process changes** were used.

STATUS: DONE
