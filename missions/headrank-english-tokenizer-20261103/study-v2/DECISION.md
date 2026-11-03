# SCO-513 — Output-head rank and English tokenizer co-design, study v2

**Date:** 2026-11-03. **Source baseline:** Tensor64 commit `40dbdaf495765412e05da9b1d453c7b9b0a71036`, with exact executed-source/calibration SHA-256 receipts. **Owner decision preserved:** V=16,384, rank 128, untied factor head, separate cartridge input embeddings remains the provisional incumbent. This study does not freeze model geometry, tokenizer, placement or the final ABI.

**Disposition:** the CPU simulation and source-accounting study is complete. It identifies a reproducible frontier for qualification, not a demonstrated quality optimum. Rank192 is the first challenger. Actual champion memory/layout, physically measured alternative-rank execution, matched held-out BPB and answer quality remain distinct acceptance gates. See `MEMORY_AUDIT.md`, `tokenizer/` and `qualification/` for the complete lane evidence.

## 1. Decision and its confidence

**RETAIN PROVISIONALLY:** V16K/r128/untied geometry. Prefer resident factors if a complete champion layout proves fit; streaming B is a fallback to measure, not a prerequisite inferred from the old additive table.

**QUALIFY FIRST:** V16K/r192/untied. In the calibrated historical dense execution shape it adds about 1.00% token time and 544,896 B of packed head storage. That is a useful quality experiment; no trained result currently establishes its benefit.

**KEEP ON THE FRONTIER:** V12K/r128 and V24K/r128 as English-tokenizer alternatives. The latter requires only 1.695% greater bytes/token to break even on resident-head SIM token time, before encoder, memory and quality differences. V32K remains a research option, but source-derived output-buffer growth invalidates the earlier optimistic resident fit screen.

**DEFER:** padded r96 as a memory optimization: it saves only 8,256 B of head payload versus r128 at 16K. Compact r96 retains a meaningful memory reduction, but adds 524,288 CPU tail MACs per 16K output and needs measured latency and packed correctness.

**QUALIFY AFTER r192:** r256, where an actual layout and quality gain warrant it. Keep dense512 as a quality reference; resident dense is costly and streaming is a different execution hypothesis. Genuinely tied factors are a separate model/ABI arm because they change input embeddings and their computation.

Confidence is high in the reproduced deterministic outputs and source-derived tile/buffer arithmetic; limited for extrapolated ranks, placement, current champion peak, tokenizer generalization and trained quality. No unmeasured axis is assigned a favorable default.

## 2. What was reproduced and expanded

The original 24-arm CSV reproduced **byte-for-byte**, SHA-256:

`81e7c83fe821611cae7551b1eccac00d65e43d43ac6f3ea7f1fd255a6a890576`

The original CSV, manifest, completion marker, source files and calibration traces were hash-checked before/after each reproduction. The CSV and completion bytes agree across runs; the committed decision and handoff remain byte-identical to `40dbdaf4`.

A final audit found an intervening change to the shared temporary `headrank_manifest_v1.json`: the first run recorded `4df1c3c39e27560ee6f2a82ceb666d42eeffb419ddd55ca25feec9bc6967a9de`, while the final run recorded `13d4d59eb83adc67981f1055b44be8c045a4152ad64bec1c804f933cfd60ae35`. Its current generation timestamp is 19:06:41Z, between the guarded runs. The producer is not established, and earlier manifest bytes were not found in the examined evidence paths. Both guard receipts and a copy of the currently observed manifest are retained in `ORIGINAL_METADATA_DRIFT.json`. Do not claim uninterrupted preservation of that temporary metadata file; the exact CSV reproduction claim is unaffected.

The extended sweep contains **30 core arms**: V8K/12K/16K/24K/32K × ranks64/96/128/192/256/full dense512. It retains legacy values and separately computes an explicit padded execution-shape hypothesis. A **120-row screening matrix** crosses these with resident/streamed heads and untied/genuinely tied embeddings. A separate compact-r96 table records its unknown CPU-tail timing.

The complete matrix deliberately sets actual linked peak, actual streamed added latency, trained BPB and answer quality to null when unmeasured. Budget booleans are screening arithmetic, not hardware fit certificates. The full 30/120-row outputs and calibration-source receipts are private artifacts referenced in `RECEIPTS.json`; public/tracked code contains the reproduction recipe and aggregate findings.

### Representative resident-head screen

All timings below are **SIM** for the old dense G5/R2/F1344, fast-PI, `p5_sd8_hold_steady` schedule. They are **not** the current MoE+Engram champion. Storage and the revised memory sensitivity are **ANALYTIC**. Rank96 uses padded B128 here.

| V | Rank | Packed head B | Tick ms/token | Change vs16K/r128 | Revised old-dense memory sensitivity B | Stretch margin B |
|---|---:|---:|---:|---:|---:|---:|
| 12K | 128 | 825,600 | 820.139 | −0.845% | 6,871,536 | 1,485,692 |
| 16K | 64 | 544,896 | 818.915 | −0.993% | 6,623,088 | 1,734,140 |
| 16K | 96 padded | 1,081,536 | 826.969 | −0.019% | 7,159,984 | 1,197,244 |
| **16K** | **128** | **1,089,792** | **827.127** | **baseline** | **7,168,496** | **1,188,732** |
| **16K** | **192** | **1,634,688** | **835.381** | **+0.998%** | **7,713,904** | **643,324** |
| 16K | 256 | 2,179,584 | 843.566 | +1.987% | 8,259,312 | 97,916 |
| 16K | dense512 | 4,227,072 | 873.864 | +5.650% | 10,305,776 | −1,948,548 |
| 24K | 128 | 1,618,176 | 841.146 | +1.695% | 7,795,184 | 562,044 |
| 32K | 128 | 2,146,560 | 855.123 | +3.385% | 8,421,872 | −64,644 |

“Revised memory sensitivity” means the old dense additive estimator, corrected for selected tile/buffer differences, **plus the historical 671,824 B estimator miss**. That miss is neither a universal correction nor a confidence interval. Tokenizer structures, final display, input ABI, exact allocator/stack lifetime and other deployment choices remain unpriced; the table is not a complete footprint. A negative margin rejects that particular arithmetic scenario, not every possible layout.

The rank 192 SIM differs slightly from the original 835.311 ms because v2 explicitly scales the 128-row requantization term with rank. The legacy value remains in the CSV. Neither the constant nor rank-linear rule has been physically validated at 192.

## 3. Physical evidence versus extrapolation

Ten stored timing-table entries were compared exactly to the original two physical probe summaries; all matched. Each summary has nine ladder blocks with nine reps per block. The second probe also records matching cached/uncached output CRCs in all blocks. This is a new **HOST source audit of old PHYS results**, not a new console run.

| Physical probe | Measured head RSP ratio versus dense8K | MAC-linear ratio |
|---|---:|---:|
| Rank128, V8K | 0.2630 | 0.2656 |
| Rank128, V12K | 0.3856 | 0.3906 |
| Rank128, V16K | 0.5085 | 0.5156 |
| Dense, V16K | about 1.999 | 2.000 |

The rank 128 probe grounds relative scaling over 8K–16K. It does not validate r64/r96/r192/r256, vocabularies 24K/32K, complete-model vocabulary changes, tied inputs or head streaming.

Probe absolute RSP timings are not substituted for end-to-end timings: the probe dispatches one command per 64-column group while the calibrated e2e kernel uses a different command shape. The same distinction applies to uncached versus cached output unpack.

From the calibrated e2e service terms, the 16K/r128 head RSP+CPU+invalidate+epilogue subtotal is **28.595 ms**, about **3.46%** of simulated token wall. Rank192 is 36.807 ms/4.41%; rank 256 is 45.020 ms/5.34%. These are service subtotals, not overlap-aware marginal wall measurements. They explain why head rank can have a large memory effect but a modest whole-token timing effect in this particular schedule.

## 4. Memory and residency findings that change decisions

### Use all three budget tiers correctly

- Historical strict high-water: **7,597,480 B**.
- Owner-approved stretch: **8,357,228 B**.
- Physical Expansion Pak: **8,388,608 B**.

Stretch leaves 31,380 B to physical capacity. A complete measured peak must include the executable, stack, resident tensors, live stream buffers, KV/scales, Engram, output state, tokenizer, display, queues and instrumentation. Summing only model tensors cannot establish fit.

### Correct the vocabulary-dependent buffers

Current source has distinct float32 logits and int32 Q6 arrays, another 65,536 B raw RSP output allocation and 128 B guards. In a full-output implementation, 8K→16K adds 65,536 B;8K→32K adds 262,144 B. Current arrays/parser still need explicit retargeting. Above16K, raw output must grow or become chunked.

This moves the old 32K/r128 sensitivity from 8,159,728 B to **8,421,872 B**, which is 33,264 B above physical capacity. It invalidates the old “under stretch by 197,500 B” inference for the same unaliased full-output scenario.

### Reconcile the old champion rather than trusting either sign of error

The historical champion screen starts with 7,924,104 B measured for synthetic-route P1/P1G. The deferred real-router P3p measured 8,152,736 B; their 228,632 B difference is not automatically a universal router increment.

Conversely, the anchor already contains the legacy 8K dense tied head/embedding, **2,113,536 B**. The old formula adds the new rank head without documenting removal of the old table. Correct substitution can reduce memory, while real routers, tokenizer/display and other live state increase it. A blanket subtraction or blanket addition would both be premature.

SCO-303's existing owner must bind exact allocations and lifetimes to the real champion build. No new duplicate console task or SC64 session was started by this study.

### Price streaming as a schedule

A source-grounded prototype uses 128-row B windows. With A resident and two 64-byte aligned windows:

| V16K rank | A + two B windows B | B DMA bytes/token with aligned strides | Bandwidth-equivalent time at fast64KiB rate |
|---|---:|---:|---:|
| 128 | 49,536 | 1,056,768 | 54.308 ms |
| 192 | 74,368 | 1,589,248 | 81.672 ms |
| 256 | 99,072 | 2,113,536 | 108.616 ms |

These reservations exclude all output/state/descriptor costs. The transfer arithmetic uses the physical64KiB fast-PI probe rate, approximately19.459 MB/s. It is not a measured 8KiB-window rate or added token-wall latency. Chunk startup, overlap, prefetch lifetimes and shared RDRAM/PI/RSP contention still need a physical trace. The whole head remains backed in cartridge storage.

### Tying has real costs

Mathematically, genuine tying uses `E[token]=B[token,:]A` and `z=B(Ah)`. It removes the separate dense input table but adds 65,536 input-projection MACs at r128 or 98,304 at r192, plus row decode/quantization.

The same quantized A must work in both directions. An 8×64 scale tile becomes64×8 after transposition; ordinary independent requantization changes its values. A compatible transposed kernel, different scale representation or a revised jointly trained ABI must prove numerical parity. Current Torch tying is not a demonstrated deployed N64 tied-input implementation.

At V16K, the separate dense input table is 4,227,072 B with shared-tile scales. A proposed 272-byte row-packed format uses 4,456,448 B. The 229,376 B difference and contiguous-row access are an explicit exporter/ABI choice. The tiled format does not provide a contiguous258-byte row read.

## 5. English-tokenizer evaluation and native ABI

The tokenizer lane's report and machine-readable metrics are authoritative for the completed HOST panel. Its policy is to compare identical original bytes, retain native student controls and use no teacher tokenizer, translator head, token-remapping weights or host token bridge on the N64. Narrowing the student alphabet must be a versioned input/output ABI choice, with explicit rejection/normalization behavior; there is no arbitrary-Unicode output requirement.

Tokenizer compression and model quality remain separate. Evaluate all requested vocabulary sizes on source-pinned, source-balanced English prose, dialogue, factual explanations, names, numbers, punctuation and Markdown, reporting long-tail decomposition and encoder/decoder cost. Do not impose a 16-byte piece cap without a measured benefit.

Generated final-text throughput is:

`visible English bytes/sec = visible output bytes / complete generation time`.

For a matched resident-model SIM comparison, V24K/r128 needs more than 1.695% additional bytes/token and V32K/r128 more than 3.385%, before additional costs. Special/control/thinking tokens consume execution time but emit no user-visible bytes and must stay in the denominator. Input encoding and first-token latency must be reported separately and also included in an end-to-end response metric.

Full trained likelihood uses summed negative log probability divided by the count of original evaluated bytes and log(2). A canonical-tokenization BPB comparison is operational sequence likelihood, not the exact marginal probability over every possible alternate segmentation; label it accordingly. Truncation, Unicode normalization, excluded text and byte masks must be identical or explicitly versioned. A source-only compression win is not a trained BPB/answer-quality win.

### Completed HOST panel: compression is promising, tails are mixed

All eight candidates encoded the same **444 assistant messages / 153,850 original bytes** and the same **439 eligible user messages / 101,662 original bytes**. The historical Lightning-derived baseline and current selected Mellum baseline are separately identified; neither is silently replaced.

| Candidate | Assistant tokens | Assistant bytes/token | User bytes/token | New native binary assets |
|---|---:|---:|---:|---:|
| Historical Lightning subset16K | 36,779 | 4.183094 | 4.268464 | Not newly exported |
| Current Mellum selected16K | 37,447 | 4.108473 | 4.228165 | Not newly exported |
| Native English8K | 37,534 | 4.098950 | 3.896141 | 199,602 B |
| Native English12K | 34,634 | 4.442167 | 4.246710 | 340,392 B |
| Native English16K | 32,915 | 4.674161 | 4.448713 | 418,691 B |
| Native English24K | 30,644 | 5.020559 | 4.755894 | 712,865 B |
| Native English32K | 29,246 | 5.260548 | 4.965420 | 882,424 B |
| Native English16K, cap48 | 32,913 | 4.674445 | 4.448713 | 418,573 B |

Native 16K gives **11.74% more pooled assistant bytes/token than Lightning** and **13.77% more than Mellum**, but its isolated unseen-word fertility is worse: **3.464 tokens/word**, versus 3.319/3.243. On 26 authored category probes, it improves numbers and long-tail strings but loses compression on names, prose, dialogue, factual prompts and Markdown. This disagreement is a real limitation of the convenience corpus, not a result to average away.

Fit data were 8,426 assistant messages /11,798,376 bytes from two source strata. Development uses three other source families. The pinned 14,808,685-byte candidate file contains 3,370 dialogues (SHA-256 33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94). It is CANDIDATE_ONLY, source-skewed and ASCII-filtered;47 unsupported/reserved user messages were excluded equally for all candidates. Semantic near-duplicate clearance, existing-baseline exposure and the entire upstream TRAIN corpus hash are unverified. These results do not admit this corpus for quality training or certify a lockbox.

Native 16K HOST encode/decode rates were 5.003/37.707 MB/s; encode with Python input validation was4.255 MB/s. Mellum was5.442/38.895 MB/s. These are median-of-five warmed Rust-tokenizers results on the same131,388-byte timing panel, not VR4300 timings.

Native 16K's static assets comprise 189,701 B of decoder offsets/bytes,97,662 B of ordered merge records,256 B of base lookup and an optional 131,072 B hash index. Asset bytes are cartridge storage, not an automatic resident allocation. A conservative candidate encoder scratch model is 84*input_bytes−72:171,960 B at 2,048 input bytes, before alignment, additional output arrays, framing and table caches. No target C allocation or lifetime credit is measured. A 640×480 16-bit framebuffer, for scale only, would require614,400 B per buffer; whether any such display allocation is additional to the benchmark anchor must be reconciled explicitly.

The proposed research ABI uses98 ordinary ASCII bytes and nine native controls, rejects unsupported bytes/reserved spellings, performs no normalization, and needs no translation weights. All native v1 exports matched Rust IDs on 158 independent fixtures /35,904 bytes;14 forbidden-input checks passed, all development round trips passed, and the 16K refit was byte-identical. The cap48 arm saves 118 static bytes and two development tokens, insufficient evidence for a universal piece cap. Active ABIs and tokenizer artifacts remain unchanged.

The first optional hash index had poor low-bit mixing despite correct results. A separately versioned v2 index is now HOST validated, without refitting or changing tokens, source bytes, table capacity or asset totals. At native 16K, querying every merge once reduced mean/p95/max successful probes from 24.879/111/340 to 1.496/4/20. For 16,384 deterministic absent pairs, the values fell from 20.888/109/344 to 2.451/7/23. The actual assistant development encoding workload averaged 1.703 probes across 394,680 lookups.

All six candidates matched Rust token IDs using the actual compiled C binary lookup on the original 158 fixtures and every shared assistant/user development message, with exact decode and all 14 rejection cases passing. The 49 original run files and nine preexisting tokenizer files passed before/after SHA checks. Source, compiler and index hashes are in `tokenizer/index-v2/results.json`. This closes the poor-mixing implementation defect; VR4300 arithmetic, PI/cache behavior, target allocation and encoder speed remain unmeasured. The original v1 report and assets are retained.

**Recommendation from this panel:** qualify native 12K/16K after the same-tokenizer r128/r192 comparison, using balanced fresh English sources and real trained quality. Keep24K/32K as later frontier candidates. HOST compression multiplied by SIM token rate is a planning proxy only; final English bytes/sec must be measured from generated output and complete elapsed time.

## 6. Trained-model qualification

The existing SCO-396 runner genuinely ties A/B input/output and hardcodes rank 128. Changing only that rank changes both input and output architecture; it cannot isolate the requested untied output-head comparison. Its earlier151M MoE32 experiment also differs from the physical champion.

The qualification lane therefore stages an isolated untied rank 128/rank 192 comparison, with common body/input initialization, original-byte data boundaries, matched padded-head compute, native control handling and explicit export/parity gates. Its actual status and any readiness-run results are in `QUALIFICATION_GATES.md` and `qualification/`. A few optimizer steps qualify the harness only.

### Completed bounded GPU readiness pair

The exact champion-shaped padded-r192 graph had **933,219,840 parameters**, including the large Engram lookup tables. On a fresh canonical GPU1 lease, the two untied arms completed **four finite updates each** in a 95.313-second run. Peak reserved CUDA memory was17,809,014,784 B for r128 and17,788,043,264 B for r192 (about16.59/16.57 GiB). Initial loss matched; masked r128 extra-B gradients were exactly zero while r192 extension gradients were live. Both packed heads have the expected byte counts.

This used the **historical Mellum16K** tokenizer and the existing UNCLEAN readiness records:437 assistant bytes plus 779 prompt bytes per arm, with four inner-development records totaling465 assistant bytes. The observed inner-dev canonical-token-path text BPB values 3.27089/3.26951, excluding EOS/control loss, are not independent quality evidence or a rank selection. The active Lightning/native-control tokenizer is not promoted or replaced by this canary.

The actual Windows entry/core digests matched the frozen v1 source pins retrospectively. GPU1 holder `SCO-513-rankpair-gpu1-144372` released successfully, native PID 144372 exited and GPU1 returned to 52 MiB/0%; GPU0 DeepSeek remained active. An independent review found source-attestation and failure-cleanup gaps in the v1 harness. That successful run and its source are retained. A separate v2 now attests the executing files before admission, retains ownership after worker failures or uncertain CUDA cleanup, writes a receipt even if cleanup fails, and releases through an expected-holder check after confirmed worker exit when needed. Eleven native Windows CPU lifecycle regressions passed, in addition to nine original model/packing tests. All 12 v1 and 17 v2 source pins matched. V2 has not been GPU-executed or fault-injected against a real lease; these are source/CPU readiness checks. No replay is needed to preserve the completed v1 run's bounded claims.

The readiness run also observed expert-drop fractions of about 0.456–0.571 on tiny batches. Routing/capacity behavior needs examination before a quality experiment. No actual generated-text throughput or independent answer quality was measured.

Promotion requires:

1. **Geometry and data:** same intended champion body, tokenizer and original-byte spans; disjoint TRAIN/dev/acceptance sources; train no locked or held-out examples. Preserve both equal-byte and equal-compute evidence rather than conflating them.
2. **Training:** at least the predeclared seed/block replication, convergence and loss/answer checks; quantify BPB and task-quality uncertainty. Compare head rank before changing tokenizer or tying simultaneously.
3. **Export:** generalized rank/vocabulary header, exact INT4/Q15 tile contract, padding zero nibble8, activation rounding and stop/control semantics. A float-QAT test is not physical packed-kernel parity.
4. **Memory:** exact linked/loaded layout plus measured high-water/lifetime overlap at contexts128 and 256, under stretch. Include final encoder/decoder/display.
5. **Execution:** repeated physical complete-generation timing and visible-byte output, with the current SC64 owner/lock. Separate full-token wall, head stages, input encode, final-text bytes/sec and correctness.
6. **Adoption:** an alternative must demonstrate a worthwhile quality or visible-English-throughput improvement while satisfying the actual memory/correctness contract. Hardware-only dominance does not establish quality dominance.

The prior 0.010 BPB allowance is a proposed margin, not a measured rank 128/dense result or owner-approved automatic freeze. Thresholds and statistical unit must be preregistered before looking at final held-out comparisons.

## 7. Evidence and reproducibility

- **PHYS:** earlier rank 128/dense head probes, PI sweep and identified historical high-water measurements; originals retained.
- **SIM:** exact 24-arm reproduction; expanded 30 arms; derived head service subtotals, with extrapolation flags.
- **HOST:** source-hash audits, tokenizer measurements and deterministic correctness checks; any GPU canary remains a host training experiment.
- **ANALYTIC:** tile/scales/padding,120 placement/embedding scenarios, buffer/lifetime inventory, ROM/SD and bandwidth arithmetic.
- **OPEN:** actual champion peak, physical non128 ranks/streaming/tied-input execution, representative trained BPB and answer quality.

The scripts accept write-once output directories. Run from the canonical checkout with the existing cached environment:

```sh
uv run --offline --no-project --with simpy --with numpy python -B \
  missions/headrank-english-tokenizer-20261103/study-v2/tick/sweep.py --out NEW_PRIVATE_TICK_DIR
uv run --offline --no-project --with simpy --with numpy python -B \
  missions/headrank-english-tokenizer-20261103/study-v2/tick/assemble_matrix.py \
  --tick NEW_PRIVATE_TICK_DIR --out NEW_PRIVATE_PARETO_DIR
```

The original script is invoked with only its in-process output directory redirected. No frozen source predictions are edited. Source hashes before/after detect concurrent changes to any used calibration/code file.

## 8. Ownership, retention and rollback

This study adds only `study-v2/` and its own private outputs. It does not alter issue assignments, goals, the original Tensor64 Mission, existing tokenizer artifacts, other agents' files or live sessions. Existing SCO-303/SCO-396 ownership and the SC64 lock remain the coordination authority.

Paperclip reorganized the Runtime/Inference ownership during the study. At the 19:46:04Z read-only check, SCO-513 was blocked by automatic recovery because its original assignee was no longer invokable; this study did not create or repair that administrative condition. The result is delivered on the existing issue for Lead and the current owner, without creating a replacement execution or changing assignments.

Lead coordination is recorded in SCO-396 comment `cbf0d352-5391-4c01-a74e-a61450940a8e`. The completed GPU1 readiness pair used fresh canonical admission and its own issue-scoped lease, preserving GPU0 DeepSeek and other existing leases. The worker exited and the lease was released; no GPU job from this study remains running.

Keep private evidence through the architecture review and at least 2026-11-30; retain failures and superseded derived runs alongside final receipts. Retire only after accepted artifacts and hashes are archived. Roll back by reverting only the study's scoped commit(s), after checking concurrent modifications; never reset the shared checkout or delete original evidence. No production runtime default or model selection was changed.

## 9. Research context

Low-rank output capacity can constrain conditional distributions, so rank 128 cannot be declared quality-optimal from timing alone. This is consistent with the softmax-bottleneck literature, but those papers do not predict this student's optimal rank or justify importing a different output architecture without measuring its N64 cost.

- Yang et al., *Breaking the Softmax Bottleneck* (ICLR2018): https://arxiv.org/abs/1711.03953
- Godey et al., *Why do small language models underperform?* (2024): https://arxiv.org/abs/2404.07647
- Bunzeck and Zarrieß, *GPT-wee* (BabyLM2023): https://aclanthology.org/2023.conll-babylm.2/

The discriminating next result is a source-pinned untied rank 128/rank 192 trained comparison paired with SCO-303's actual champion allocation substitution and physical execution. The incumbent remains in place while those measurements are qualified.
