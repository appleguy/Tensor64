# DRAFT — Preregistration and power estimate: matched V16K r128 vs r192 untied-head CE

**Status: DRAFT, NOT FROZEN.** This document is a proposal for the Tensor64 Lead. It freezes nothing, authorizes nothing and selects nothing. Only the Lead can freeze it, and only after the prerequisites in §6 are owned and the open decisions in §9 are answered. Issue: SCO-638.

**Scope.** It specifies a two-arm, matched, untied-output-head teacher-forced cross-entropy comparison at vocabulary 16,384 between output-head rank 128 and rank 192 on the same body, initialization, tokenizer and original-byte data spans. It fixes the primary metric, statistical unit, test, decision threshold, secondary metrics, the sample size required for a stated target power, and the stopping and outcome rules.

**It does not** launch, retrain, evaluate, download or admit anything, and it contains no measurement of r128-vs-r192 quality. Every number below is either a citation of an existing artifact or ANALYTIC arithmetic derived from such a citation (§5 is the arithmetic ledger, §10 the evidence register). No number here is a new physical measurement.

**Evidence classes:** ANALYTIC (arithmetic, thresholds, sample sizes), HOST (already-published CPU/Windows-host measurement), SIM (already-published simulator estimate), PHYS (already-published console measurement). Extrapolation is never labelled PHYS.

Paths below are relative to the canonical checkout `/Volumes/NVM/AI_Coding_Projects/Tensor64` unless absolute. Line numbers are `file:line` at HEAD `9e7a7c8a`; every cited artefact was re-hashed at `77e34bd5` and is byte-identical (§10), so the line numbers remain valid there.

---

## 1. Fixed identities

A rank comparison is only interpretable if rank is the only difference. These are frozen identity fields; any deviation voids the comparison and requires re-preregistration.

| Field | Frozen value | Authority |
|---|---|---|
| Body architecture | `lightning16k_moe_engram_rank128_arch_draft_v1.json`: hidden 512, 10 experts F640 + shared F704, five groups × two physical blocks, two loops per group, top-1 previous-token routing, Engram V2 (two orders, four heads) | `missions/headrank-english-tokenizer-20261103/study-v2/QUALIFICATION_GATES.md:9`, `qualification/READINESS_RESULTS.md:11-12` |
| Parameter count | 933,219,840 (padded rank-192 training graph, both arms) | `QUALIFICATION_GATES.md:11`, `READINESS_RESULTS.md:13`, `DECISION.md:169` |
| Input embedding | independent dense input embedding, untied factorized output head | `QUALIFICATION_GATES.md:21`, `READINESS_RESULTS.md:14` |
| Initialization | shared body/input state plus a **nested** rank-192 head: `head_a` `[512,192]`, `head_b` `[192,16384]`; the extra 64 columns of `head_a` random, the corresponding leading-zero rows of `head_b`; r128 masks `head_a[:,128:]`/`head_b[128:,:]` gradients and pins `head_b[128:,:] = 0` | `QUALIFICATION_GATES.md:21` |
| Execution shape | both arms execute the padded rank-192 graph; r128 is trimmed only at export | `QUALIFICATION_GATES.md:11,21` |
| Tokenizer | historical Mellum-derived 16K, SHA-256 `cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582`, EOS=0/PAD=1 and rendered role text preserved | `QUALIFICATION_GATES.md:19`, `READINESS_RESULTS.md:15` |
| Data spans | identical original documents, identical order, identical original-byte boundaries per arm; every source/document digest recorded | `QUALIFICATION_GATES.md:17,43`, `QUALITY_PLAN.md:43,45` |
| Seeds | 1996, 1997, 2027 (first three), then 2028, 2029, then 2030, 2031, 2032 | `experiments/teacher_transfer_v1/lightning16k_freeze_packet_draft_v1.md:93` |
| Optimizer / LR | AdamW 0.002; WSD with 0.1 cooldown and 0.1 minimum-LR fraction; 100 warmup updates; weight decay 0.1 | `experiments/teacher_transfer_v1/lightning16k_ce_control_owner_selection_v1.md:52` |
| Schedule | 1,526 updates, batch 32, sequence length 256, gradient accumulation 16, 131,072 positions/update; QAT onset 0.20 with 4-bit fake quantization; compile model; static MoE dispatch; finite guard abort | `lightning16k_ce_control_owner_selection_v1.md:52` |
| Loss | teacher-forced CE only; no KD, no teacher access | `QUALIFICATION_GATES.md:19` |

**Data budget (ANALYTIC, inherited, must be confirmed against P1).** 1,526 updates × 131,072 positions = 200,015,872 positions per seed; at the measured 4.213646 original bytes per non-special token that is approximately 842,796,167 source bytes per seed (`lightning16k_ce_control_owner_selection_v1.md:54`). Both arms consume the *same* original-byte spans; the exact usable position count must be confirmed after materialising the new replay and against the admitted corpus, and an under-run is reported, never silently padded.

**Two comparisons, kept separate.** `QUALITY_PLAN.md:43` and `DECISION.md:179` require equal-original-byte and equal-compute evidence to be reported separately and never conflated. This preregistration registers the **equal-original-byte** arm-set as primary (§2), because BPB per original byte is defined against original bytes (`QUALITY_PLAN.md:45`). The equal-compute/time arm-set is a **separate secondary registration** and cannot be used to rescue or overturn the primary result.

**Tokenizer caveat (Lead decision).** Mellum16K is the only tokenizer whose source-loader and EOS/PAD rendering are actually exercised end-to-end (`QUALIFICATION_GATES.md:19`, `READINESS_RESULTS.md:30`). It is *not* the incumbent Lightning-derived candidate or the ASCII-native typed-control candidate. Choosing it here keeps the harness proven but leaves the study comparing ranks under a tokenizer that is not the deployment incumbent. The alternative — pinning the incumbent Lightning-derived SHA as the frozen tokenizer — is **open decision D1** (§9). Whichever is chosen, the tokenizer SHA is a frozen identity field and cannot change mid-run.

---

## 2. Primary metric and statistical unit

**Primary metric:** held-out **text BPB per original visible byte** on the canonical tokenization path,

```
BPB = (sum of teacher-forced negative log-likelihood in nats over ordinary target tokens)
      / (ln(2) * number of original visible UTF-8 bytes)
```

Authority: `QUALIFICATION_GATES.md:44` ("measure canonical-token-path text NLL divided by the original target bytes and ln(2); report EOS/control NLL separately") and `QUALITY_PLAN.md:45` (same formula, plus: never improve BPB by omitting difficult suffix bytes, shortening documents, changing target text or silently excluding failures).

- **Label required:** `canonical-tokenization`, EOS/EOT/BOS and role/control loss **excluded** and reported separately. The readiness canary uses exactly this label (`DECISION.md:171`, "excluding EOS/control loss"). Token-level perplexity is not a substitute and cannot be substituted post hoc (`QUALITY_PLAN.md:45`).
- **Denominator is original bytes, not tokens.** Equal token counts are not equal text exposure (`QUALITY_PLAN.md:43`), so the denominator is the same original byte set for both arms.
- **Truncation accounting:** complete-span coverage and context truncation are reported separately from the average, so a rank cannot win by silently fitting fewer suffix bytes (`QUALIFICATION_GATES.md:43`, `QUALITY_PLAN.md:47`).

**Statistical unit:** the **document (conversation), paired.** The paired difference is taken per document between r192 and r128 on the same document, then aggregated. Resampling is over documents, never over tokens, and dependent tokens are never treated as independent observations (`QUALIFICATION_GATES.md:44`, `QUALITY_PLAN.md:47`).

**Test.** Two-level paired design, combining within-seed and between-seed variation as `QUALIFICATION_GATES.md:44` requires:

1. **Within seed** (`k` = 1…K): paired document bootstrap over the frozen held-out panel, 10,000 resamples, giving per-seed paired mean difference `d̄_k` and within-seed variance of that mean.
2. **Across seeds:** the registered estimator of the total variance of the pooled paired mean is

   ```
   Var(Δ̂) = σ²_seed / K + σ²_doc / (K · D)
   ```

   with `K` seeds, `D` documents, `σ²_seed` the between-seed variance of the paired effect and `σ²_doc` the between-document paired variance. This is the same additive structure the project already uses and stress-tests (`experiments/teacher_transfer_v1/PAIRED_KD_ANALYSIS_README.md:38`), and the same structure the power section below inverts.
3. **Reported interval:** two-sided 95%, `Δ̂ ± 1.959963985·sqrt(Var(Δ̂))`, plus the percentile bootstrap interval from step 1 for disclosure. The decision rule uses the interval from step 3.
4. **Secondary exactness check:** a paired sign-flip (permutation) test over the K seeds. With `K = 8` its two-sided floor is `2/2^8 = 0.0078`, so a 0.05 threshold is attainable. **With `K = 3` the floor is `2/2^3 = 0.25` and the test cannot reject at any conventional level at all**; this is why three seeds are a variance pilot and not a decision (`lightning16k_freeze_packet_draft_v1.md:93`, "three seeds are descriptive and estimate variance; they do not decide a winner").
5. **Resample seed:** the bootstrap seed is frozen with this document (proposal: `20261104`, distinct from SCO-339's `20261101` so the two resamplings cannot be confused). Both `K`, `D` and the seed are frozen before any held-out arm is scored. Nothing in this preregistration is fitted after seeing a comparison (`QUALIFICATION_GATES.md:52`, `DECISION.md:186`).

---

## 3. Decision threshold and why it is this number

**Primary decision quantity: `δ = 0.010 BPB`.**

Authority and arithmetic:

| Step | Value | Source |
|---|---:|---|
| Proposed absolute margin | 0.010 BPB | `QUALIFICATION_GATES.md:56` row "Higher quality, initially r192" |
| Proposed relative margin | 0.5 % of incumbent BPB | `QUALIFICATION_GATES.md:56` |
| Incumbent BPB actually measured (V16K CE student) | 1.5512024046079145 | `experiments/teacher_transfer_v1/SCO339_PAIRED_CE_KD_GATE_20261101.md:11` (`CE_BPB.json`) |
| 0.5 % of that incumbent (ANALYTIC) | 0.007756012023 | 0.005 × 1.5512024046079145 |
| Required margin = max(0.010, 0.5 % incumbent) (ANALYTIC) | **0.010** | max(0.010, 0.007756) = 0.010 |

So the rule to freeze is: **r192 must beat r128 by at least `max(0.010 BPB, 0.5 % of that run's measured incumbent BPB)` with a 95 % interval excluding no improvement** (`QUALIFICATION_GATES.md:56`). At the currently measured incumbent the binding term is the absolute 0.010 BPB. ⚠️ The 0.5 % term must be recomputed against the *same-run* measured incumbent before freezing; if that BPB were ever above 2.0, the relative term would bind instead. It is not above 2.0 now.

**Second-order justification from the power model (§5):** 0.010 is the smallest delta this comparison can resolve at 80 % power within a plausible seed-noise budget; 0.005 needs ~21 seeds (`POWER_R128_R192_v1.json`, `seeds_only.illustrative_0.008`). Committing to 0.005 as the *adoption* threshold would commit to a comparison that cannot be afforded, which `QUALIFICATION_GATES.md:60` forbids ("if the evaluation cannot resolve the margin, classify the arms as unresolved"). 0.005 is retained only as a **sensitivity row** and is *declared unresolvable* at this budget.

**These are proposed margins, not constants** (`QUALIFICATION_GATES.md:52,60`). If the pilot variance in `PAIRED_KD_ANALYSIS_README.md:40` says both variance components are materially worse than the proxies used here, the margin must be **raised** by re-preregistration before unblinding — never lowered to manufacture a win.

---

## 4. Secondary metrics (cannot rescue the primary)

The primary metric alone is insufficient: `QUALIFICATION_GATES.md:56` also requires a task-aggregate noninferiority bound and no predeclared critical slice regression, and `QUALITY_PLAN.md:49` requires blinded answer quality, stopping/role semantics and failure logging.

| # | Metric | Definition | Predeclared rule |
|---|---|---|---|
| S1 | Task aggregate | fixed task-specific blinded rubric over identical held-out prompts, matched visible-byte and output limits, candidate identity blinded | r192 noninferior within **1 percentage point**; no predeclared critical slice regresses (`QUALIFICATION_GATES.md:56`) |
| S2 | Native stop / role behaviour | native EOS and typed control strings: reached-EOS count, control-string escaping and round-trip, stop semantics in the deployed path | any control-string escape, mis-stop or role-token leakage is a **hard failure** regardless of BPB (`QUALIFICATION_GATES.md:36,41`) |
| S3 | Repetition / collapse | median fraction of repeated emitted 4-token windows; sequences shorter than four tokens score **0**, not 1 | r192 must not be worse than r128 on the same prompts; a greedy-mode collapse matching the SCO-339 pattern is disqualifying (`SCO339_PAIRED_CE_KD_GATE_20261101.md:59,62`) |
| S4 | Failure log | every refusal, format break, nonfinite loss, dropped document and exclusion | published in full; silent exclusion is a protocol violation (`QUALITY_PLAN.md:45,49`) |

S1–S4 are **secondary**. A favourable secondary result cannot make an unresolved primary metric into an adoption (`DECISION.md:184`, "hardware-only dominance does not establish quality dominance").

---

## 5. Power estimate — ANALYTIC

**Evidence class: ANALYTIC throughout this section.** No model was trained, loaded or scored. The arithmetic is reproduced by `missions/headrank-english-tokenizer-20261103/study-v2/followups/power_r128_r192_v1.py`; its receipt is `POWER_R128_R192_v1.json`, SHA-256 `9cf1087c9cb464650edf4584f050f88087bf12fcd9f62ef53327e91204b7c32d`.

**⚠️ The load-bearing assumption, stated plainly:** *the per-document paired variance of the r128-vs-r192 difference resembles the per-document paired variance of the CE-vs-KD difference measured in SCO-339.* That assumption is **not verified**, because r128 vs r192 has never been scored on a held-out panel. §5.7 turns it into a cheap falsifiable pilot rather than a belief. Everything in §5 downstream of `σ_doc` inherits this assumption.

### 5.1 Per-document paired SD from the SCO-339 interval

Inputs (all measured, cited, then used as ANALYTIC inputs):

| Symbol | Value | Source |
|---|---:|---|
| `n_docs` | 499 | `SCO339_PAIRED_CE_KD_GATE_20261101.md:14` |
| `Δ̂` (KD − CE) | −0.000753386338 BPB | `SCO339_PAIRED_CE_KD_GATE_20261101.md:20` |
| 95 % paired bootstrap percentile CI | [−0.001920452412, +0.000414909978] | `SCO339_PAIRED_CE_KD_GATE_20261101.md:21` |
| Bootstrap resamples / seed | 10,000 / `20261101` | `SCO339_PAIRED_CE_KD_GATE_20261101.md:16` |
| Draws with KD better | 89.94 % | `SCO339_PAIRED_CE_KD_GATE_20261101.md:22` |

Arithmetic (ANALYTIC):

```
half_width_low  = Δ̂ − CI_low    = (−0.000753386338) − (−0.001920452412) = 0.001167066074
half_width_high = CI_high − Δ̂    = ( 0.000414909978) − (−0.000753386338) = 0.001168296316
se_low          = 0.001167066074 / 1.959963985 = 0.000595452816
se_high         = 0.001168296316 / 1.959963985 = 0.000596080502
se_used         = max(se_low, se_high)        = 0.000596080502   (conservative: larger half-width)
sd_doc          = se_used · √499 = 0.000596080502 × 22.338307904 = 0.013315430 BPB
```

`z = 1.959963985` is the two-sided 0.05 normal quantile and is consistent with the published interval; `√499 = 22.338307904`.

### 5.2 Independent cross-check of the same quantity

The 89.94 % figure is a second, independent estimator: if the paired bootstrap distribution were Gaussian, `P(KD better) = Φ(|Δ̂|/se)`.

```
z_from_fraction = Φ⁻¹(0.8994)            = 1.278140191
se_from_fraction = 0.000753386338 / 1.278140191 = 0.000589439518
sd_doc_fraction  = 0.000589439518 × 22.338307904 = 0.013167081 BPB
ratio = 0.013315430 / 0.013167081        = 1.011267
```

The two estimators agree to **1.13 %**. The interval-derived value is the larger, so the **conservative 0.013315430 BPB is used everywhere below**. The near-agreement also supports treating the percentile interval as approximately `±1.96 SE`, which the normal-approximation interval in §2 relies on.

### 5.3 The requirement the design must satisfy

For target power `1 − β = 0.80` (`z_β = 0.841621234`) and two-sided `α = 0.05` (`z_α = 1.959963985`), a design detects `δ` with 80 % power iff

```
Var(Δ̂) = σ²_seed/K + σ²_doc/(K·D)  ≤  δ² / (z_α + z_β)²
(z_α + z_β)² = (2.801585219)² = 7.848879739          [the "power factor"]
```

Achieved power for any `(K, D, δ)` is `Φ(δ/se − z_α) + Φ(−δ/se − z_α)` with `se² = σ²_seed/K + σ²_doc/(K·D)`.

### 5.4 Documents needed if seed noise were zero (`σ_seed = 0`, `D`-limited)

`D = ⌈power_factor · σ²_doc / δ²⌉` (ANALYTIC):

| δ (BPB) | Arithmetic | Documents |
|---|---:|---:|
| 0.005 | 7.848879739 × 0.013315430² / 0.005² = 7.848879739 × 0.0001773 / 0.000025 = 55.6 | **56** |
| 0.010 | 7.848879739 × 0.0001773 / 0.0001 = 13.9 | **14** |

So on held-out documents alone, this comparison is cheap: 14 documents would suffice at 0.010. **Documents are not the binding constraint.** Seeds are.

### 5.5 Seeds needed if held-out documents were free (`D → ∞`, seed-limited)

`K = ⌈power_factor · σ²_seed / δ²⌉` (ANALYTIC). Seed-SD values are **external proxies, not this comparison's measured variance** (`PAIRED_KD_ANALYSIS_README.md:40`, `paired_kd_power.py:124-127`):

| `σ_seed` proxy (BPB) | Origin | K at δ=0.005 | K at δ=0.010 |
|---|---:|---:|---:|
| 0.00025 | one same-recipe pair, *fixed val* panel: 0.00036/√2 (`PAIRED_KD_ANALYSIS_README.md:40`) | 1 | 1 |
| 0.00725 | the same pair on *G1*: 0.01026/√2 (`PAIRED_KD_ANALYSIS_README.md:40`) | 17 | 5 |
| 0.008 | illustrative working value (`paired_kd_power.py:124`) | 21 | 6 |
| 0.020 | adverse value (`paired_kd_power.py:126`) | 126 | 32 |

The seed term dominates overwhelmingly. At `D = 499` and `σ_seed = 0.008`, the seed term is `6.4e-5` against a document term of `0.0001773/499 = 3.55e-7` — a factor of **180**. Equivalently, one seed's variance contribution equals that of only `0.0001773/0.000064 = 2.8` documents. **The seed count, not the panel size, is the design lever**, and a 499-document panel is already ~180× more precise than the seed term permits it to matter.

### 5.6 Combined at the recommended design, and why 3 seeds cannot decide

Recommended design: **`δ = 0.010`, `K = 8` seeds, `D = 499` documents** — 8 because that is the frozen eight-seed look (`lightning16k_freeze_packet_draft_v1.md:93`), 499 because it is the existing Stage A panel (`SCO339_PAIRED_CE_KD_GATE_20261101.md:14`) so domain coverage matches an already-registered panel and the document term is negligible.

```
se² = 0.008²/8 + 0.013315430²/(8 × 499) = 0.0000080000 + 0.0000000444 = 0.0000080444
se  = 0.002836268 BPB
δ/se = 0.010/0.002836268 = 3.5258
power = Φ(3.5258 − 1.959964) + Φ(−3.5258 − 1.959964) = Φ(1.5658) ≈ 0.9413   → 94.1 %
```

Same design at `δ = 0.005`: `δ/se = 1.7629`, power `= Φ(−0.1971) ≈ 0.4218` → **42.2 %**, i.e. unresolvable.

**Three seeds at δ = 0.010, D = 499, σ_seed = 0.008:**

```
se² = 0.008²/3 + 0.013315430²/(3 × 499) = 0.0000213333 + 0.0000001184 = 0.0000214517
se = 0.0046316 ; δ/se = 2.1592 ; power = Φ(0.1992) ≈ 0.5789  → 57.9 %
```

A three-seed run at the adoption margin has well under one-in-two odds of detecting a true effect of exactly that size; it is a variance estimate, not a test, consistent with `lightning16k_freeze_packet_draft_v1.md:93`.

**Documents needed at K = 8, σ_seed = 0.008, δ = 0.010** (ANALYTIC):
`allowance = 8 × 0.0001/7.848879739 − 0.000064 = 0.0001019262 − 0.000064 = 0.0000379262`
`D = 0.0001773/0.0000379262 = 4.67 → 5 documents`.
At 8 seeds the document term is already negligible at 5 documents; the 499-document panel is chosen for **domain coverage and comparability**, not for variance. That is a deliberate, stated choice: the panel is registered before results, so it cannot be expanded later to chase significance.

**Monte Carlo check of the 94.1 % figure** (`normal seed effect, documents paired across seeds and fixed`, 20,000 trials, RNG seed `20261101` — the SCO-339 bootstrap seed, re-used here only so the arithmetic check is reproducible; it is **not** the study bootstrap seed `20261104` of §2.5): rejection rate **0.9419** vs analytic **0.9413**. The two agree to 0.06 percentage points, so the closed form is being applied correctly. This is a check of the arithmetic, not evidence about r192.

### 5.7 What the power section forces

| Realised condition | Consequence for the design |
|---|---|
| `σ_seed ≈ 0.007–0.008` (the plausible case) | 8 seeds at δ = 0.010 gives 88–94 % power; adopt the 8-seed design |
| `σ_seed ≈ 0.020` (adverse) | 32 seeds needed at δ = 0.010; the margin is **not affordable**, so the correct outcome is *unresolved* → retain r128 (`QUALIFICATION_GATES.md:60`), not a smaller sample |
| Documents | never binding; ≥ 14 needed, 499 registered for coverage |
| δ = 0.005 | 21 seeds at the working proxy; **declare unresolvable at this budget** and keep it as a sensitivity row only |

**Variance pilot (falsifiable, cheap, ordered correctly).** Because both variance components are uncertain (`PAIRED_KD_ANALYSIS_README.md:40`), this preregistration fixes — now, before any comparison is seen — the threshold, the statistical unit and the sample-size update rule, and then updates `K` and `D` from a **3-seed pilot on an admitted tuning slice**. `PAIRED_KD_ANALYSIS_README.md:40` states the governing rule verbatim: "re-estimate both variance components on an untouched CE repeated-seed pilot and update only a fresh preregistration BEFORE confirmation data access". Therefore:

1. Freeze this document (Lead).
2. Run the 3-seed pilot on the **tuning DEV** slice only.
3. Substitute the measured `σ̂_seed`, `σ̂_doc` into §5.3 and recompute `K`, `D`.
4. Re-issue the preregistration as a **new version** with the measured values; the earlier version is retained, not overwritten.
5. Only then score the untouched final EVAL panel, once (`QUALIFICATION_GATES.md:46`).

If step 3 yields `K` unaffordable, the study stops at *unresolved* — the pilot is allowed to shrink the claim, never to shrink the threshold.

---

## 6. Prerequisites still missing, with owning issue

None of these can be waived by this document. Each is a gate whose failure makes the comparison uninterpretable rather than merely imprecise.

| # | Prerequisite | Why this design needs it | Authority | Owning issue |
|---|---|---|---|---|
| P1 | **Admitted source-disjoint corpus**: Lead registers source-pinned TRAIN, tuning DEV and untouched final EVAL manifests with immutable original UTF-8 bytes, cross-split exact/near-duplicate removal and semantic-contamination testing against benchmark answers and prompts | Without it the "held-out" panel can leak into training, and BPB gains become unearned. A source-family split alone does not prove semantic independence | `QUALIFICATION_GATES.md:40`, `:43`, `QUALITY_PLAN.md:47`, `DECISION.md:179` | **NONE — genuine gap.** Verified 2026-11-04: no issue owns this. Nearest artifacts are `SCO-365` (done — `SOURCE_FAMILY_REGISTRY_v1`, a source-family registry, *not* a TRAIN/DEV/EVAL admission with dedup and contamination tests) and `SCO-309` / `SCO-295` (blocked — teacher-target shards). **The Lead must create and assign this issue; the study cannot start without it.** |
| P2 | **Router-capacity finding**: explain the 0.456–0.571 expert-drop fraction on tiny batches and bound its effect before a quality experiment | If routing capacity is mis-sized, the r128/r192 difference is confounded with routing loss and the measured effect is not attributable to head rank | `DECISION.md:175`, `READINESS_RESULTS.md:50` | **SCO-635** — status `blocked`, "[local-qwen] Router capacity: explain 0.46–0.57 expert-drop on tiny batches before r128/r192 CE run" |
| P3 | **Export / numerical-parity gate**: generalized rank/vocabulary header, exact INT4/Q15 tile contract, padding zero nibble `8`, activation rounding, detokenization, native controls and stopping semantics in the deployed path | A float-QAT or host-packed check is not physical packed-kernel parity; the rank decision is only deployable if the exported r192 head reproduces the float logits and the tokenizer round-trips | `QUALIFICATION_GATES.md:36`, `DECISION.md:181` | **SCO-340** — status `blocked`, "Freeze packed numerical ABI v2 from the SCO-173 parity failures"; supporting burst work `SCO-591` and `SCO-592`, both `backlog`, both unassigned |

**Notes on P2/P3.** Both are upstream of this study and cannot be satisfied by it: P2 determines whether the comparison is *attributable*, P3 determines whether a passing r192 result is *deployable*. This preregistration can be frozen while P2/P3 are open, but no arm may be launched until P1 is done and P2 has produced its finding; a passing P3 is required before any ADOPT under §8 becomes actionable.

---

## 7. Stopping and abort rules

These are frozen with the document. They are deliberately *not* discretionary: an abort decision is only allowed for a pre-listed condition, never because a result looks promising or disappointing.

### 7.1 Abort the whole study (no result published as a comparison)

| Trigger | Rule | Authority |
|---|---|---|
| **Corpus contamination** | any exact/near-duplicate or semantic leak found between TRAIN, tuning DEV and final EVAL, or any EVAL document reachable during training/tuning | `QUALIFICATION_GATES.md:40`, `:46` |
| **Identity breach** | body/input init hash changed, source order or byte boundaries differ between arms, tokenizer SHA differs from §1 | `QUALIFICATION_GATES.md:21`, `:23` |
| **Router-capacity unresolved** | P2 produces no attributable finding, or shows the expert-drop regime invalidates a rank comparison | `DECISION.md:175` |
| **Nonfinite training** | any nonfinite loss or gradient in any arm (the trainer already carries a finite guard abort) | `lightning16k_ce_control_owner_selection_v1.md:52`, `QUALIFICATION_GATES.md:23` |
| **Masking contract broken** | masked r128 tail gradients not exactly zero, or r192 extension gradients not live | `QUALIFICATION_GATES.md:23` |
| **Metric integrity broken** | primary metric computed with EOS/control loss included, over tokens instead of original bytes, or with silently excluded documents | `QUALIFICATION_GATES.md:44`, `QUALITY_PLAN.md:45` |
| **Unclean environment** | lease not cleanly released, allocator cap exceeded, GPU0/SC64 interference | `QUALIFICATION_GATES.md:72` |

### 7.2 Abort a single arm/run (retain the failed attempt, do not silently retry)

- Per-arm guard checked at step boundaries (not an in-flight kernel interrupt) — `QUALIFICATION_GATES.md:72`.
- 85 % allocator cap, 2 GiB reserve beyond the estimate — `QUALIFICATION_GATES.md:72`. The measured peaks are 16.5859375 GiB (r128) and 16.56640625 GiB (r192) on the padded r192 graph **HOST** (`READINESS_RESULTS.md:39-40`), so headroom is thin and a longer schedule must re-admit.
- Each failed attempt stays distinguishable from a later corrected attempt; source/environment repairs are documented, never overwritten — `QUALIFICATION_GATES.md:74`.
- Retention through 2026-11-30 for initial/final checkpoints, source snapshots, failed preflights, logs and run receipts — `QUALIFICATION_GATES.md:74`.

### 7.3 Stopping rules

- **Schedule is the stopping rule.** Fixed 1,526 updates (`lightning16k_ce_control_owner_selection_v1.md:52`); the checkpoint rule and stopping criterion are predeclared (`QUALIFICATION_GATES.md:42`). No early stop on a promising trend.
- **One look.** Final EVAL is scored once, after the design is fixed (`QUALIFICATION_GATES.md:46`). Any interim look requires a multiplicity rule pinned *before* P results (`lightning16k_freeze_packet_draft_v1.md:93`); the simplest compliant design is a single look at `K = 8`.
- **Pilot then confirm.** Only the tuning DEV slice is touched by the 3-seed variance pilot; final EVAL stays untouched until the re-issued preregistration exists (§5.7).

---

## 8. Outcomes for r192: ADOPT / QUALIFY / REJECT / UNRESOLVED

Evaluate in this order. **UNRESOLVED is the default when the interval is wider than the margin**; it is not a fallback for a disappointing result.

| Verdict | Condition on the primary metric | Consequence |
|---|---|---|
| **ADOPT** | `Δ̂ ≥ δ` **and** 95 % interval excludes 0 **and** S1 noninferior within 1 pp with no predeclared critical slice regression **and** S2/S3 clean **and** all correctness gates pass | r192 *passes the quality gate* and becomes **eligible** to proceed to the memory/execution gates (`DECISION.md:182-184`). It does **not** become the deployment incumbent: this study measures no physical memory residency, no physical timing and no N64 throughput, so `QUALIFICATION_GATES.md:64,66` and `DECISION.md:182-183` remain open. |
| **QUALIFY** | 95 % interval excludes 0 in favour of r192 but `Δ̂ < δ` | Statistically real, practically below the adoption margin → **retain r128/16K**, record r192 as frontier evidence. Any further spend needs its own preregistration, not an extension of this one. |
| **REJECT** | 95 % interval excludes 0 **against** r192 (r192 measurably worse) | Close the r192 line. Do not re-test it under a different tokenizer to rescue the hypothesis; r256 and tokenizer variants require their own preregistrations (`QUALIFICATION_GATES.md:48,60`). |
| **UNRESOLVED** | interval spans 0, or its half-width exceeds `δ` after the full 8-seed budget, or P1/P2/P3 fail, or `σ̂_seed` is so large that `K` is unaffordable | **Retain r128/16K** and publish the arms as unresolved (`QUALIFICATION_GATES.md:60`: "if the evaluation cannot resolve the margin, classify the arms as unresolved and retain r128/16K"). No winner is declared from noise. |

**Cost side of the tradeoff, for the ADOPT discussion only.** All of these are already published; none is re-measured here:

| Quantity | r128 | r192 | Δ | Class | Source |
|---|---:|---:|---:|---|---|
| Packed head bytes (8×64 tiles, 2-byte scales) | 1,089,792 | 1,634,688 | +544,896 (**exactly +50.0 %**) | HOST (measured exporter) | `QUALIFICATION_GATES.md:36`, `READINESS_RESULTS.md:43` |
| Token time, old dense G5/R2/F1344 schedule | 827.127 ms | 835.381 ms | +0.998 % | SIM | `DECISION.md:44-45` |
| Stretch margin (8,357,228 B budget, revised estimator) | 1,188,732 B | 643,324 B | −545,408 B | ANALYTIC | `DECISION.md:44-45`, budget `QUALIFICATION_GATES.md:64` |

⚠️ Note the 512-byte residual: the margin falls by 545,408 B while the packed head grows by 544,896 B. The difference is **not** explained by head bytes alone; the revised estimator carries other corrected tile/buffer terms and is explicitly "not a complete footprint" (`DECISION.md:51`). Do not present `544,896` as the whole memory cost of r192.

`QUALIFICATION_GATES.md:56` allows a physical slowdown above 10 % only with an explicit stated quality/speed tradeoff. r192's **SIM** +0.998 % is far inside that bound, but it is a simulator estimate of the *old dense* schedule, not the current MoE+Engram champion, and it is **not** a physical measurement of the model under test. That measurement belongs to `DECISION.md:183`, not here.

**No promotion of a measurement into a claim.** A BPB win here says the *trained student compresses held-out English text better per original byte*. It says nothing about factual recall, names or numbers (`QUALITY_PLAN.md:49`), nothing about N64 residency, and nothing about generated bytes/second.

---

## 9. Open decisions for the Lead (must be answered before freeze)

| ID | Decision | Options | Why it cannot be decided here |
|---|---|---|---|
| **D1** | Frozen training/EVAL tokenizer | (a) historical Mellum16K `cd8250ba…7582`, harness already exercised (`QUALIFICATION_GATES.md:19`); (b) pin the incumbent Lightning-derived candidate and exercise its loader first | (b) is the tokenizer the deployment incumbent would use, but its source-loader/EOS-PAD rendering has not been exercised by this harness; picking it adds a plumbing risk to a quality experiment. Draft proposes (a) for harness safety and labels the result as *conditional on a non-incumbent tokenizer*. |
| **D2** | Confirmation panel | (a) reuse the 499-document Stage A panel (`SCO339_PAIRED_CE_KD_GATE_20261101.md:14`); (b) a fresh admitted panel of the same size | The 499-document panel has already been used for the CE-vs-KD decision, i.e. it is a *second use* of a panel that informed earlier adaptive choices. `QUALIFICATION_GATES.md:46` asks to preserve a fresh final check when many candidates are selected adaptively. (a) is cheaper and comparable; (b) is stronger. Draft's power numbers hold for either, because documents are not binding (§5.7). |
| **D3** | Bootstrap resample seed | proposal `20261104` | Convention only; must be frozen so the resampling is not chosen after seeing results. |
| **D4** | Owner of P1 (corpus admission) | must be assigned | No issue currently owns it (§6). |

Decisions D1–D3 must be recorded in the frozen version of this document. D4 must exist as a real issue with an assignee before any arm is prepared.

---

## 10. Evidence register

Line-number citations are only meaningful if the cited bytes are pinned, so every artefact whose content this document depends on numerically is hashed here. All hashes are SHA-256: taken at HEAD `9e7a7c8a`, re-verified byte-identical at `77e34bd5`.

| Artefact | SHA-256 |
|---|---|
| `missions/headrank-english-tokenizer-20261103/study-v2/QUALIFICATION_GATES.md` | `29784b09c43b4585aa7ed08cf33bcdb509cdf5a1df52768a4c7b17ad55576fe0` |
| `missions/headrank-english-tokenizer-20261103/study-v2/DECISION.md` | `ba5067b84bb8db040dcd55e0339a144cf3e680524db153e1c81f1fe8969fa0a5` |
| `missions/headrank-english-tokenizer-20261103/study-v2/qualification/READINESS_RESULTS.md` | `e1fb9985400fcb256c073046f1479f65094a62e0f7aace2cb46a162b574caa2c` |
| `missions/headrank-english-tokenizer-20261103/study-v2/tokenizer/QUALITY_PLAN.md` | `69463571e3475721aed5645b99ce74cf1aa4a28338ea345c3f08b9efb9ee2d12` |
| `experiments/teacher_transfer_v1/SCO339_PAIRED_CE_KD_GATE_20261101.md` | `de3300bd761c1e32850ef340a253ea91b09dac5f5d947735e1d2b0c3fa58e589` |
| `experiments/teacher_transfer_v1/PAIRED_KD_ANALYSIS_README.md` | `d90f489973adf5ed97ba06e707d7a62148dd830753710aa9c886808156e7a2ee` |
| `experiments/teacher_transfer_v1/lightning16k_freeze_packet_draft_v1.md` | `7e1086dd8a06510b439c9221119e04316a03c407006c8d796a6e397ac4c1ca3e` |
| `experiments/teacher_transfer_v1/lightning16k_ce_control_owner_selection_v1.md` | `e154f153fbf8355fe4afc06008d5f6158d039f11e6078536759b620291a57a5b` |
| `…/study-v2/followups/power_r128_r192_v1.py` | `805244c1e3e7fe90c3c17182e49ab932cb0acf21e25f7be968ddf3d851ed464f` |
| `…/study-v2/followups/PREREG_R128_R192_DRAFT_v1.md` (this file) | self-referential; recorded in the SCO-638 comment |
| Private receipt `POWER_R128_R192_v1.json` (ANALYTIC, 9,001 B) | `9cf1087c9cb464650edf4584f050f88087bf12fcd9f62ef53327e91204b7c32d` |
| Private receipt location (not committed) | `/Volumes/NVM/Tensor64-Private/working/overnight-sco627/d0646e95-c913-4563-ab87-02b9969e476f/POWER_R128_R192_v1.json` |

Reproduce the ANALYTIC section:

```
uv run --offline --no-project python -B \
  missions/headrank-english-tokenizer-20261103/study-v2/followups/power_r128_r192_v1.py \
  --out /ABSOLUTE/NEW/PRIVATE/POWER_JSON
```

The script refuses to overwrite an existing receipt, uses only the standard library, and writes nothing outside `--out`.

---

## 11. Acceptance check

| Requirement | Status | Evidence |
|---|---|---|
| Header says DRAFT, not frozen | ✅ | line 3 of this file |
| Fixed identities (body, init, tokenizer, data spans, seeds, optimizer/LR, steps) | ✅ | §1, 11 rows, each with a `file:line` |
| Equal-byte and equal-compute arms kept separate | ✅ | §1 last two paragraphs (`QUALITY_PLAN.md:43`, `DECISION.md:179`) |
| Primary metric, canonical-tokenization label, original-byte denominator | ✅ | §2 (`QUALIFICATION_GATES.md:44`, `QUALITY_PLAN.md:45`) |
| Statistical unit = document, paired; resampling over documents | ✅ | §2 (`QUALIFICATION_GATES.md:44`, `QUALITY_PLAN.md:47`) |
| Test named with resample count | ✅ | §2 item 1: paired document bootstrap, 10,000 resamples, frozen seed |
| Decision threshold with rationale, not invented | ✅ | §3; `max(0.010, 0.005 × 1.5512024046079145) = 0.010` (`QUALIFICATION_GATES.md:56`, `SCO339…:11`) |
| Secondary metrics: answer quality, stop/role, repetition | ✅ | §4 S1–S4 (`QUALIFICATION_GATES.md:56`, `QUALITY_PLAN.md:49`, `SCO339…:59,62`) |
| Power section derives per-document paired SD with shown arithmetic | ✅ | §5.1 (7 lines of arithmetic), §5.2 independent cross-check (1.13 % agreement) |
| Documents and seeds needed for 0.005 and 0.010 at 80 % power | ✅ | §5.4 (56 / 14 docs), §5.5 (K table at both deltas), §5.6 (combined) |
| Marked ANALYTIC with the r128-vs-r192 ≈ CE-vs-KD variance assumption stated | ✅ | §5 banner + §5.1 + `assumptions` in the receipt |
| Prerequisites with owning issue | ✅ | §6: P1 unowned (stated as a gap, not invented), P2 = SCO-635, P3 = SCO-340 / SCO-591 / SCO-592 |
| Stopping / abort rules | ✅ | §7 (7 abort classes, per-arm aborts, one look, retention) |
| ADOPT / QUALIFY / REJECT for r192 | ✅ | §8, plus UNRESOLVED default |
| Every number cites `file:line` | ✅ | all values in §3, §5, §8 carry a source column; derived values show their formula in-line |
| Power arithmetic reproducible from a stated formula | ✅ | §5.3 formula + `power_r128_r192_v1.py` + receipt SHA |
| Receipt actually reproduced, not just asserted | ✅ | a second run to a disposable path returned a receipt identical to the deposited one except `created_utc` (`receipts equal ignoring created_utc: True`) |
| Citations still valid after HEAD moved | ✅ | HEAD advanced `9e7a7c8a` → `77e34bd5`; all 8 registered artefacts re-hashed and byte-identical (§10) |
| No invented numbers | ✅ | every input is a citation; every derived value is printed by the script |
| Nothing launched | ✅ | CPU-only, stdlib-only; no model, GPU, lease, SC64, API or service touched |
