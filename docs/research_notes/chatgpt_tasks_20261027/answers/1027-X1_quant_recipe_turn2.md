<!-- ChatGPT Web (GPT-6 High) output, copied UNMODIFIED below this banner 2026-10-27; a PROPOSAL until verified by the reviewer lane and t64-codesign (verified/wrong table pending). Source task dir in AI_Agent_Runtime/state/zd/. -->

# Lightning-30B-A3B quantization: follow-up decision (2026-10-27)

**Decision:** Keep `H-NL4-PROTECT` first; make the GGUF **MTP-free at HF conversion**, and do a no-imatrix fit/speed probe before quality calibration. Critical correction: **b11846 defaults to NOT loading MTP weights into GPU buffers**, even if they exist in the GGUF. Removing them saves file/disk bytes, not that amount of GPU memory again. No GPU, cloud inference, WRX80, or console actions taken.

**Provenance:** Source inspected read-only at pinned llama.cpp commit `1a24df163920a4744a95373d178d790b72a9bb2f` (the repo's b11846 base), not extrapolated from upstream master. Code URLs below use that commit. Prior local source: `docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md` §§1,3–5 and `docs/research_notes/2026-10-25_teacher_score_qwen_owner_retry_v1.md`, “Final scoring status.”

## 1. MTP conversion, loading, and revised sizing

**PINNED-CODE:** `convert_hf_to_gguf.py:125, 275–283` supports `--no-mtp`/`--no-nextn` and checks `supports_mtp_export`. `conversion/nemotron.py:423–429,479–493,509–517,590–592` explicitly supports Nemotron-H MTP export, skips every `mtp.*` tensor when `no_mtp` is set, avoids adding its trailing layer, and omits NextN metadata. Thus use **conversion-time omission**, not post-hoc GGUF surgery. `llama-quantize --exclude-weights` is an *imatrix exclusion* (`tools/quantize/quantize.cpp:138–141,263–286`), **not a tensor-removal flag**. `--prune-layers` is not the preferred MTP exclusion contract.

**PINNED-CODE, surprising:** `src/llama-model.cpp:3375–3388` sets `load_mtp=false` in `llama_model_default_params()`; `:3916–3934` sets `TENSOR_SKIP` for MTP; `src/models/nemotron-h.cpp:49–54,147–185` propagates that flag; `src/llama-model-loader.cpp:1185–1194` ignores skipped tensors before buffer allocation. Therefore the stock/default *main-token model* does **not** put MTP weights in GPU buffers. `src/llama-quant.cpp:995–998` sets `load_mtp=true` **only for quantizer tensor processing**. Previous “54/54 layers” logs alone are not evidence that nextn tensors occupied GPU. **UNVERIFIED:** whether the custom WRX C-API scorer explicitly overrides `load_mtp`, and the actual Q4_K_M per-tensor MTP size. Inspect its model-params assignment and per-buffer receipts before treating the GPU savings as proven zero.

**ANALYTIC from inspected 14 shard headers:** MTP contains 1,335,325,952 parameters: 1,277,165,568 routed-expert and 58,160,384 others. Removing it saves about 834,726,400 bytes from PROTECT if experts are IQ4_NL and the rest BF16, or roughly 794 MB from ROOM/REPAIR3 with MTP non-expert Q8/BF16 choices. Exact converter metadata/alignment shifts are UNKNOWN.

**Recomputed conditional file sizes** use 25,635,840 B GGUF overhead held constant and 32-block IQ4_NL (18 B/32), Q8_0 (34 B/32), Q5_0 (22 B/32), BF16 (2 B/weight), retaining small FP32 correction biases. Values are *ANALYTIC estimates*, not built files. For projected peaks: previously measured Q4_K_M scoring peak **MEASURED-WRX 24,109 MiB**, full GGUF **MEASURED-WRX 25,430,729,344 B**. Because default runtime skipped old MTP, the correct transfer formula is `P_new ≈ 24109 + (S_new_noMTP - [S_old_full - S_old_MTP])/2^20 + Δworkspace`. **HYPOTHESIS:** take old MTP size as 994,372,096 B (Q5_0 on its experts, BF16 on other tensors), pending histogram; set unknown `Δworkspace=0`.

| Recipe, without MTP | GGUF size ANALYTIC | Peak HYPOTHESIS | Margin to 21,504 MiB HYPOTHESIS |
|---|---:|---:|---:|
| **H-NL4-PROTECT** | **20.955 GB** (19.516 GiB) | **20,789 MiB** | **715 MiB** |
| H-NL4-ROOM | 20.063 GB (18.685 GiB) | 19,938 MiB | 1,566 MiB |
| H-NL4-REPAIR3 | 20.542 GB (19.131 GiB) | 20,395 MiB | 1,109 MiB |

These are **not verified fit results**. The earlier estimate that removing MTP reduces allocated GPU peak by its full GGUF byte count was too optimistic. The file size accounting is stronger than the peak prediction. Quantizer/loader allocations and resident MTP treatment must be verified in actual logs.

Pinned-source permalink prefix: https://github.com/ggml-org/llama.cpp/blob/1a24df163920a4744a95373d178d790b72a9bb2f/

## 2. Experts: quality, imatrix, calibration coverage

**HYPOTHESIS ranking at native row widths of 32 multiples:** `Q5_0` (5.5 bpw) generally highest fidelity, **`IQ4_NL` (4.5 bpw)** next, **`Q4_1` (5.0 bpw)** a possible rival to IQ4_NL, then `Q4_0` (4.5 bpw). The middle order is *not established* for this ReLU-squared MoE and should not be treated as a strict inequality. Compared at equal 4.5 bpw, build IQ4_NL first and Q4_0 as the controlled challenger. Q4_1 and selective Q5_0 buy extra precision and cost extra bytes. All use 32-element blocks and are dimension-compatible. Routed experts are packed 128-way, so insist on per-expert tensor type/count verification.

**PINNED-CODE:** `ggml/src/ggml-quants.c:4938–4961,5049–5064` uses supplied importance weights in IQ4_NL's weighted error minimization; `:2071–2096,2129–2139` does so for legacy Q4_0. `ggml/src/ggml.c:8143–8170` passes the imatrix through to these quantizers. Neither requires an imatrix (`src/llama-quant.cpp:882–901`). Also `src/llama-quant.cpp:805–821` slices packed expert imatrices by expert. Hence no-imatrix is a **valid fit probe**, while an imatrix can alter resulting weights/quality.

**EXTERNAL (published, not transferable):** llama.cpp [PR #4969](https://github.com/ggml-org/llama.cpp/pull/4969), Jan 2024, reports for Q4_0 on Llama-v2-7B perplexity 5.9635→5.9107 and relative PPL error 2.86%→1.95% after adding imatrix support (other listed models vary). It is not evidence for Nemotron or its KD BPB. Upstream [perplexity example](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) shows an IQ4_NL imatrix-built score but **no paired no-imatrix IQ4_NL control**, so a numerical IQ4_NL imatrix benefit is **UNKNOWN**, not an invented percent. (Accessed 2026-10-27.)

**Rare-expert coverage cannot be specified by a universal token count.** Measure each per-layer expert inclusion probability `p_(l,e)` on eligible native-token training text. There are **ANALYTIC 23×128=2,944** layer/expert cells. To get at least one hit in every cell with a union-bound miss probability ≤0.01 under independent stationary sampling, a sufficient **HYPOTHESIS/ANALYTIC** scale is `N >= ln(2944/0.01)/p_min ≈ 12.59/p_min`; this is **only one hit**, not a useful imatrix. For a minimum 128 selections/cell, use binomial lower-tail bounds with observed lower confidence bounds on `p_min`, or measure actual counts. Under **TOY uniform** six-of-128 sampling, ~4,240 tokens meet the conservative bound, but rare experts can need orders of magnitude more. If `p_min=0`, no finite N guarantees coverage.

**Proposed prereg gate:** sample training-only native teacher positions in increments of 65,536, up to 1,048,576, reporting every layer/expert count; require at least 128 activations in all 2,944 cells to claim complete minimum coverage. If not met, mark `IMATRIX-COVERAGE-INCOMPLETE`; do **not** borrow evaluation windows or claim rare-expert protection. The count threshold is HYPOTHESIS and tests coverage, not statistical sufficiency of activation distributions.

## 3. Deterministic REPAIR3 selection

Freeze a separate disjoint calibration set (not imatrix text or confirmation panels), ordered by SHA-256 of source ID, balanced across the five domains. Evaluate **32,768 native teacher-token positions** initially; if any of 2,944 expert cells has <32 routes, double to 65,536, 131,072, then at most **262,144** eligible positions. If still below the 32-hit threshold, return `NO_REPAIR_SELECTION` and stop this arm. These are **HYPOTHESIS** budget/coverage gates, not a claim of sufficient data.

For each of the 23 main MoE layers `l`, replay its BF16 **input hidden states and BF16 router decisions** identically with (a) BF16 routed up/down, (b) IQ4_NL routed up/down, (c) Q5_0 routed up/down. Hold shared expert, router, residual and all other layers BF16. Define `r_l = [Σ_i ||y_i^IQ4 - y_i^BF16||² − Σ_i ||y_i^Q5 − y_i^BF16||²] / [Σ_i ||y_i^BF16||² + 1e-12]`, with `i` spanning replay positions. Use FP64 accumulation and finite-only deterministic reduction; nonfinite aborts the arm. Here `y` is the **routed contribution before residual addition**; the fixed shared contribution cancels.

Select the three **largest strictly positive** `r_l`; tie within 1e−12 by **smaller original layer ID**; require all three positive, otherwise stop with `NO_REPAIR3`. Freeze the three IDs, scores, inputs, seed, token hashes and code revision **before any Stage A/B/confirmation scoring**. This is a local error proxy; it does not guarantee global BPB improvement. Run full-model paired confirmation only on the frozen repaired file.

## 4. Imatrix-free fit probe and exact type map

**Yes:** No-imatrix IQ4_NL with an explicit type map is structurally sufficient to **measure VRAM residency** and a preliminary **forward/top-32 cache throughput** at `n_batch=512` with 1, 4 and 8 distinct sequences. It is **not** a quality test, and routing-dependent speed may change after imatrix. Keep identical context/KV/state/compute configuration and use the real C-API full-logit+projection+write path. Use distinct fresh processes and capture the **maximum** peak across configurations. Do not infer cached-position/s from `llama-bench` generation speed.

Convert first (exact flag exists in pinned b11846):
```bash
python convert_hf_to_gguf.py MODEL_HF_DIR --outtype bf16 --no-mtp --outfile lightning-no-mtp-bf16.gguf
```

`tensor_types.txt` (**first matching regex wins**, pinned `src/llama-quant.cpp:743–799`):
```text
^blk\.[0-9]+\.ffn_(up|down)_exps\.weight$=IQ4_NL
.*=BF16
```
The first regex matches packed main expert projections; the catch-all preserves every other eligible 2D/3D tensor. Norms/1D stay original. Check **actual GGUF tensor names** against this contract; source name inference is not a substitute for a dump.

```bash
llama-quantize --dry-run --tensor-type-file tensor_types.txt --output-tensor-type BF16 --token-embedding-type BF16 lightning-no-mtp-bf16.gguf lightning-no-mtp-iq4nl.gguf IQ4_NL
llama-quantize --tensor-type-file tensor_types.txt --output-tensor-type BF16 --token-embedding-type BF16 lightning-no-mtp-bf16.gguf lightning-no-mtp-iq4nl.gguf IQ4_NL
```

These flags and format appear in pinned `tools/quantize/quantize.cpp:121–164, 431–437`. No `--imatrix`, no `--pure` necessary because both quantizable categories are assigned explicitly. Expected quantized main expert tensors: **ANALYTIC 46** if fused per-layer by up/down; 23 up and 23 down. Verify 23 actual main MoE layer IDs, zero MTP tensors and zero unexpected Q5_0/F16 fallbacks. **UNVERIFIED:** local GGUF metadata and actual scorer invocation; check before build.

Abandon the recipe upon the first of: **(1)** nonmatching expert names/types, unsupported b11846 IQ4_NL packed expert CUDA kernel, or unintended conversion change; **(2)** measured peak >21,504 MiB or inadequate reserve in any of 1/4/8 sequence probes; **(3)** nonfinite/incorrect logits, or unusable real cache-writing throughput against a predeclared project floor. A flat quant's BPB failure alone does **not** abandon an imatrix-quality attempt.

## 5. Long-context Mamba-2 state tests

The ~300-token/1,024-byte scoring windows hide accumulated recurrent behavior. Inspect the runtime allocation and precision: HF config requests FP32 SSM cache, but ggml may use different actual state layouts; pin the **actual** llama.cpp state/KV types and buffer sizes. Then compare BF16 trunk and candidate using **continuous native teacher-token streams** of **1,024, 4,096, and 16,384 tokens** (HYPOTHESIS diagnostic horizons) with identical BOS/reset and chunking. Measure:

- **SSM recurrence:** state tensor dtype, magnitude quantiles, saturation/underflow/nonfinite count, per-layer BF16-vs-quantized state norm/cosine and drift versus position; optional controlled FP32 vs F16/BF16 state trial only if independently supported without changing weights.
- **Conv state:** ring-buffer precision, length, initial padding, boundary carry, per-channel absolute/relative error, and an identical stream processed as one continuous sequence versus multiple 512-token chunks. Detect unintended resets at window/shard/document boundaries.
- **Predictive consequence:** native-token NLL/BPB, full-softmax KL and router top-6 overlap for early/middle/late regions; projected top-32 mass/tail and aligned-row agreement. Measure first few positions after deliberately forcing a reset, and at 256/512/1,024/4,096-token offsets.
- **Equivalence:** equal logits for a single stream scored as one prefill versus chunked forward passes with retained states, at matched precision. A divergence here is a backend/state-lifecycle bug, not a quant-quality result.

The full-window diagnostic is separate from short-window admission quality; never change the scored context policy midway. No runtime timing prediction is made.

## RESULT

**Found:** pinned b11846 converter genuinely supports `--no-mtp`, default target loader **skips MTP tensors**; revised file sizes and corrected non-double-counted VRAM projections; executable regex type map, calibration-count gate, objective three-layer repair rule and long-context state test. **Evidence:** exact source paths/lines cited throughout; Tensor64 repo paths in opening. **UNKNOWN:** custom WRX scorer `load_mtp` override, actual existing Q4_K_M MTP quant histogram, resulting file sizes, runtime buffer deltas, fit, BPB/KL and cache-write throughput. **Recommendation:** MTP-free PROTECT, no-imatrix structural fit probe, then independent imatrix-quality quant and confirmation. No hardware actions performed.

STATUS: DONE
