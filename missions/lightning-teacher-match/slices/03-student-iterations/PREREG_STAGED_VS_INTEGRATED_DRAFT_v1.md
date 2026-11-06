# DRAFT — Preregistration and power estimate: staged vs integrated student curriculum order

**Status: DRAFT, NOT FROZEN.** This document is a proposal for the Tensor64 Lead. It freezes nothing, authorizes nothing and selects nothing. Only the Lead can freeze it, and only after the prerequisites in §8 are owned and the open decisions in §11 are answered. Issue: **SCO-639**; target issue: **SCO-302** (`57289782-346f-4474-a045-2f6f1cc14cc6`, status `in_progress` after the 2026-11-06 board reopen — the stale SCO-339/SCO-309 blocker pair was dropped per SCO-864; see §0).

**SCO-302 status is untouched by this document.** It is `in_progress` after the board reopened it on 2026-11-06; the stale `blocked` references in this document (and the SCO-339/SCO-309 blocker pair) no longer apply per SCO-864 — see §0. Nothing here changes its assignee or claims any remaining gate is resolved.

**Scope.** It specifies a two-arm, matched, **ordering-only** comparison between a **sequential (staged)** and a **blended (integrated)** presentation of the same convention-education mixture to the same student, at identical cumulative supervised positions, identical source multiset, identical initialization, tokenizer, teacher targets, optimizer, QAT schedule and paired seeds. It fixes the primary metric, statistical unit, test, decision threshold, secondary metrics, the sample size required at three effect sizes, the GPU-hours implied, and the stopping and outcome rules.

**It does not** launch, retrain, evaluate, download, cache, admit, lease or restart anything, and it contains no measurement of staged-vs-integrated quality. Every number below is either a citation of an existing artifact or ANALYTIC arithmetic derived from such a citation (§5 is the arithmetic ledger, §12 the evidence register). No number here is a new physical measurement. **Nothing was launched** (`nothing_launched: true` in both receipts).

**Evidence classes:** ANALYTIC (arithmetic, thresholds, sample sizes, run counts), HOST (already-published CPU/GPU-host measurement), SIM (already-published simulator estimate), PHYS (already-published console measurement). Extrapolation of a HOST measurement is labelled **HOST input, ANALYTIC extrapolation**; it is never PHYS and never a full-run measurement.

Paths below are relative to the canonical checkout `/Volumes/NVM/AI_Coding_Projects/Tensor64` unless absolute. Line numbers are `file:line` verified at HEAD `f19038b7`; every cited tracked artefact was re-hashed at that HEAD and is recorded in §12, so the line numbers remain valid while those SHA-256 values hold. The two private receipts in §5 carry their own SHA-256 and are outside the repository. The `f19038b7` HEAD pin itself is now stale (canonical HEAD has moved past it); §0 records the superseding state.

---

## 0. G2-B reconciliation gap note (added 2026-11-06; DRAFT, nothing frozen)

This section is a gap note, not a freeze. The Lead reroute (SCO-864, 2026-11-05) dropped the stale blockers this draft was written against (SCO-339 done / G2 FAIL; SCO-309 parked to backlog), re-pointed the comparison work onto the **G2-B data mix and exposure plan** (`experiments/g2b_sft_design/PREREG.md`), and resumed it once SCO-869 landed (board-confirmed done, commit `cf98e914`). The board then reopened SCO-302 as `in_progress` (wake `5d41ddf1`, 2026-11-06). Nothing in this section changes any frozen value elsewhere in this draft; it records which parts are now stale, what replaces them, and what the remaining gates are.

- **P1 corpus admission is done, UNCLEAN** — SCO-873 completed 2026-11-06: TRAIN 43,778 / DEV 240 / EVAL 240 registered; 0 exact and 0 near cross-split pairs; all 178+4+297+2 contamination items excluded individually. Manifest SHA prefixes TRAIN `08069dd4549b`, DEV `d4110072779f`, EVAL `8345032b3701`; receipt `/Volumes/NVM/Tensor64-Private/working/corpus_admission_p1_v1/receipt.json` (SHA prefix `6889757488bd`). Residuals: 10 seen / 10 unseen labels unconfirmed, phase manifests unbound, 35/25/20/15/5 shares unmet, full G2-B freeze still HOLD.
- **P2 general TRAIN corpus is now bound (T-65, commit `fe37b104`; UNCLEAN)** — `corpus_admission_p2_v1/`, receipt SHA `1095cbec…`, TRAIN manifest SHA `11bd54e9…`: 789,952 docs, 3,622,594,489 UTF-8 bytes, **851,765,788 measured unique TRAIN tokens** under `21e89114`. Because unique tokens exceed 750M, the four-epoch cap allows the full 3,001,548,800 main target with the nominal 22,900/19,465 updates and **no reduced-data exposure** — this removes the reduced-target caveat on the 29.90 h/run basis below (the decisive 2-seed run is now definitively ≈119.6 GPU-h, not conditional). This confirms, not changes, the G2-B cost re-expression; the G2-B freeze itself remains a candidate (HOLD) with Nov 9 targets and the all-DCLM curriculum-share / chat-manifest / seen-unseen residuals open, so this draft is still not re-issued.
- **G2-B evaluation-side bindings landed (commits `d965a42b`, `273092b7`, `747eeb14`)** — `d965a42b` binds the G2-B deterministic evaluation protocol in `experiments/g2b_evaluation_v1/` (README, inventory, `scoring_protocol.md`, `score_g2b.py`, MANIFEST.sha256); `273092b7` reconciles that binding evidence; `747eeb14` preserves the terminal P2 CPU recovery result (+9 lines in `experiments/g2b_sft_design/run_p2_cpu_recovery.py`). None of these changes any value in this draft.
- **SCO-302 rebind artifact landed (commit `c36a3e0e`, 2026-11-06; UNCLEAN, nothing launched)** — corrected two-arm ordering scheduler `experiments/convention_curriculum_v1/g2b_staged_integrated_rebind_v1.py` (schema `g2b-staged-integrated-rebind-v1`): v1-style minimax cumulative-profile placement over whole examples (replacing the v1 bang-bang placement); control stable [0,0.85] @95/5 + decay @77.5/22.5, challenger phase1 [0,0.425] @97.5/2.5 + phase2 [0.425,0.85] @92.5/7.5 + identical decay, both profiles integrating exactly to endpoint 0.92375/0.07625. `test_g2b_staged_integrated_rebind_v1.py` green 29/29 (repo `.venv`, ~30 s). Deterministic dry-run receipt `g2b_rebind_dryrun_receipt_v1.json` in the same directory (canonical manifest SHA-256 `50cdd52bdd69f95b84e40e0e76e0a4309d6018f06e478d75857bcbb50d6dbeb2`); full 4,055,851-byte manifest blob `/Volumes/NVM/Tensor64-Private/sco302/g2b_rebind_dryrun_manifest_20261106.json` (file SHA-256 `a1ae02e59f1c2f1bcd9157ac2bb7f8bc96adc88cf5f4193ff66cac36aa4b8908`). Dry-run facts: bounded synthetic pool (4,000 examples, exact 1e9 bytes, exact endpoint mix); the pool's measured distinct-label bound is 13,042, so the 5,000,000 default milestone was scaled to 13,042 for the dry run only (production milestone unchanged); all four arm/seed blocks reach it at save boundary 999,161,856 (= 7,623 × 131,072, zero overshoot); every span share within 0.1 pp of target; final running mix exactly at the endpoint in every block.
- **G2-B full freeze remains HOLD.** Open items: T-26/T-39/T-40 phase manifests and sampler bindings, Nov 9 targets, and the DCLM curriculum-share / chat-manifest / seen-unseen residuals listed above. No fresh GPU admission or UUID-matched lease is recorded; the launch gate is unchanged.
- **G2-B re-expression of the §7.2 verdict (ANALYTIC — §5.8, added 2026-11-06).** Under the bound G2-B evaluation (`d965a42b`), the primary metric is sealed held-out BLEU-4 on the 240-row P1 EVAL split, the pilot horizon rebinds to the 5,000,000-distinct-label milestone, and the scorer's bound seed contract is K=2 (`score_g2b.py:12,98`). The verdict re-expresses as: power essentially unchanged (≈0.420 at K=2, D=240 vs 0.422 at D=499), but the old GO branch is no longer affordable — K=6 now costs 358.81 GPU-h ≈ 62 % of the 576 GPU-h theoretical maximum of an unshared 4090 over the remaining ≈24-day window through Nov 30 end, before any isolation or shared-use deduction, and is not buyable with the $92.14 remaining Runpod balance. Expected outcome without a Lead re-authorization of compute: UNRESOLVED-underpowered. Nothing is frozen.
- **Stale-to-G2-B mapping.** Where this draft still cites the pre-reroute design, the G2-B successor is:

| Stale in this draft | Location | G2-B successor |
|---|---|---|
| 45/45/10 whole-run mix and 70/25/5 · 45/45/10 · 20/65/15 stage split | §1 | 95/5 stable + 77.5/22.5 decay + SFT exposure plan (`g2b_sft_design/PREREG.md` §1) |
| 499-document panel and `σ_doc` borrowed from SCO-339 | §2, §5 | fresh SCO-873 EVAL 240 (≥200 requirement met); variance proxies re-estimated on the G2-B panel |
| 1.551 incumbent anchor | §3 | not an anchor under G2-B (`PREREG.md:55` — "1.551/1.270 not anchors"); re-score fresh EVAL |
| 1,526-update / 200M-position horizon at 1.887 h/run | §7 | 22,900 + 1,280 updates; same 29,443 pos/s rate → 28.32 + 1.58 = 29.90 h/run; a decisive 2-seed run ≈ 119.6 GPU-h vs the old 7.55 |
| "`blocked` on SCO-339 and SCO-309" | §7.2, §8 | dropped per SCO-864; the live gates are the G2-B freeze bindings + fresh admission + D1–D6 |
| HEAD pin `f19038b7` | §12 | stale; canonical HEAD at this refresh (2026-11-06) is `3896ef81` (supersedes the earlier `c36a3e0e` note; post-draft commits `4644fed2`, `fbc6bc23`, `db4bf375`, `7ed886a1`, `3896ef81` touch only G2-B fixture/canary files, `tools/kvslot` and `experiments/t64_quality` queue files, none of them this draft) |
| D4 horizon choice (5M vs 1,526-update) | §11 | re-opened in G2-B terms: 5M unique-label milestone vs the full schedule |

- **Compute authority (recorded for completeness; not an admission):** one 4090 now plus $100 all-in through Nov 30; T-43 Runpod spend $7.86 / $92.14 remaining. **No fresh resource admission is recorded in this document**; any GPU launch still requires fresh read-only admission plus a UUID-matched lease (P7).

---

## 1. Fixed identities

An ordering comparison is only interpretable if **order is the only difference**. These are frozen identity fields; any deviation voids the comparison and requires re-preregistration.

| Field | Frozen value | Authority |
|---|---|---|
| Control arm (integrated / blended) | whole run at **45 % prose / 45 % grounded dialogue / 10 % persona**, checked within ±0.5 pp in every 10 % window of supervised positions | `missions/lightning-teacher-match/slices/03-student-iterations/SPEC.md:26`; `experiments/convention_curriculum_v1/staged_integrated_schedule_v1.py:50,59` |
| Challenger arm (staged / sequential) | first 20 % of supervised positions at **70/25/5**, middle 60 % at **45/45/10**, final 20 % at **20/65/15** | `SPEC.md:26`; `staged_integrated_schedule_v1.py:51-58` |
| Cumulative mixture | identical between arms; both equal the pool's own mixture, which feasibility requires to be 45/45/10 within tolerance | `staged_integrated_schedule_v1.py:51-59,192`; `launch_plan_20261103/LAUNCH_PLAN.md:98` |
| Arm content | each arm is a **permutation of the same pool** — same source multiset, no item added or removed to satisfy a phase target | `staged_integrated_schedule_v1.py` module docstring; `LAUNCH_PLAN.md:98` |
| Architecture / init | same student architecture and initialization across arms | `SPEC.md:25`; `LAUNCH_PLAN.md:98` |
| Tokenizer | same tokenizer across arms | `SPEC.md:25`; `LAUNCH_PLAN.md:98` |
| Source / fact-family split | same split across arms; source and fact families may not cross train vs dev | `SPEC.md:25`; `SCO301_HEALING_CURRICULUM_ABLATION.md:46` |
| Teacher / cache / projection | same teacher targets and cache projection across arms | `SPEC.md:25`; `LAUNCH_PLAN.md:98` |
| Optimizer / LR schedule | same optimizer and LR schedule across arms | `SPEC.md:25`; `LAUNCH_PLAN.md:98` |
| QAT / deployed quantization schedule | same schedule across arms | `SPEC.md:25`; `LAUNCH_PLAN.md:98` |
| Cumulative supervised positions | identical across arms, counted in **loss-masked supervised target positions**, not files or requests | `SPEC.md:25`; `TRAINING_HANDOFF.md:83`; `staged_integrated_schedule_v1.py:59` |
| Seeds | **paired**: each seed runs both arms from the same initialization and stream | `SPEC.md:25,27`; `LAUNCH_PLAN.md:98` |
| Loss | the same held-out loss definition in both arms | `SCO301_HEALING_CURRICULUM_ABLATION.md:52` |

**Cumulative-position accounting is the load-bearing invariant.** `SPEC.md:26` and `LAUNCH_PLAN.md:98` both require the *cumulative* mixture to be identical; the challenger differs only in *when* each format is presented. `TRAINING_HANDOFF.md:83` forbids counting files or model requests instead of accepted supervised tokens. The arithmetic that proves this is already implemented and tested: `staged_integrated_schedule_v1.py` (`schedule_arm`, `verify_ordering`, `build_manifest`) builds both arm orderings from one pool and raises `ScheduleToleranceError` if any span drifts beyond `TOLERANCE = 0.005` (±0.5 pp) at `:59`, with unit coverage in `experiments/convention_curriculum_v1/test_staged_integrated_schedule_v1.py` (landed as SCO-632, commit `9e7a7c8a`). That satisfies acceptance item 1 of `SPEC.md:32` with no new code.

**What is *not* frozen here.** Per-seed weight init SHA, the exact admitted pool manifest and its SHA-256, and the position horizon are all owned elsewhere (§8). This document fixes the *design*, not those artefacts. If the pool manifest or init differs between arms, the comparison is void, not merely weakened.

---

## 2. Primary metric and statistical unit

**Primary metric:** held-out **text BPB per original visible byte** on the same document panel for both arms,

```
BPB = (sum of teacher-forced negative log-likelihood in nats over ordinary target tokens)
      / (ln(2) * number of original visible UTF-8 bytes)
```

This is the metric the programme already uses for a matched student comparison and the one whose variance is actually measured: `SCO339_PAIRED_CE_KD_GATE_20261101.md:20` reports "KD minus CE, bits per byte" over a fixed 499-document panel, and `PAIRED_KD_ANALYSIS_README.md:26` defines the per-document mapping `bpb = nll_nats/(log(2)*utf8_bytes)` together with `eos_scored=False` and `full_target_coverage` checks.

- **Denominator is original bytes, not tokens.** `LAUNCH_PLAN.md:41` and `TRAINING_HANDOFF.md:83` both insist on counting accepted supervised *positions/bytes*, never files or requests; equal token counts would not be equal text exposure.
- **EOS/control loss excluded and reported separately**, matching the scoring contract at `PAIRED_KD_ANALYSIS_README.md:26` (`eos_scored=False`).
- **The panel is fixed before any arm is scored** and the same 499 document SHA keys are used for both arms, as in `SCO339_PAIRED_CE_KD_GATE_20261101.md:14`. It cannot be expanded after results to chase significance (§5.6).

**Statistical unit:** the **document, paired**, with seeds as the outer level. The treatment is `Δ = BPB_integrated − BPB_staged`, so **positive Δ favours staged**. Per seed `k`, the paired per-document differences give `Δ̂_k`; the seed-level set `{Δ̂_1 … Δ̂_K}` is the confirmatory sample.

**Test.** Two-level, matching the structure `PAIRED_KD_ANALYSIS_README.md:30` already implements:

1. **Within seed:** paired document bootstrap over the frozen panel, 10,000 resamples, giving per-seed `Δ̂_k` and its within-seed variance.
2. **Across seeds:** an exact one-sided seed-level sign-flip test on `{Δ̂_k}` against the threshold of §3, plus a crossed two-level bootstrap that resamples training seeds and draws the **same held-out document IDs within frozen strata across all seeds** (`PAIRED_KD_ANALYSIS_README.md:30`), so shared-document correlation is preserved.
3. **Reported:** the crossed-bootstrap two-sided 95 % interval and per-domain (source-group) means, so a pooled win cannot conceal a domain regression (`PAIRED_KD_ANALYSIS_README.md:30`, `SCO301_HEALING_CURRICULUM_ABLATION.md:52`).

Resampling is over documents and seeds only; tokens are never treated as independent observations.

**Alpha spending.** If a multi-look design is ever used, the spending schedule is the existing one: a three-seed look spends 0 (pilot only), five seeds spend 0.03125 and stop on pass, the final eight-seed look spends 0.01875 (`PAIRED_KD_ANALYSIS_README.md:32`). Because §5 shows the five-seed look sits exactly on the 80 % boundary at δ = 0.010 under the plausible seed SD (0.796 at `σ_seed = 0.008`, 0.867 at 0.00725), **this preregistration registers a single-look design** and does not claim a sequential benefit.

---

## 3. Decision threshold and why it is this number

**Primary adoption threshold: `Δ ≥ +0.010 BPB` (staged better than integrated) with the one-sided 95 % crossed-bootstrap lower bound above 0.010.**

Arithmetic, on the same rule the sibling preregistration already uses (`missions/headrank-english-tokenizer-20261103/study-v2/followups/PREREG_R128_R192_DRAFT_v1.md:76-86`):

| Step | Value (BPB) | Source |
|---|---:|---|
| Proposed absolute margin | 0.010 | `PREREG_R128_R192_DRAFT_v1.md:82` |
| Proposed relative margin | 0.5 % of incumbent | `PREREG_R128_R192_DRAFT_v1.md:83` |
| Incumbent actually measured on the same 499-document panel | 1.5512024046079145 | `PREREG_R128_R192_DRAFT_v1.md:84`, itself citing `SCO339_PAIRED_CE_KD_GATE_20261101.md:11` (`CE_BPB.json`) |
| 0.5 % of that incumbent (ANALYTIC) | 0.007756012023 | 0.005 × 1.5512024046079145 |
| Required margin = max(0.010, 0.5 % incumbent) (ANALYTIC) | **0.010** | max(0.010, 0.007756) = 0.010 |

So the rule to freeze is: **staged must beat integrated by at least `max(0.010 BPB, 0.5 % of that run's measured incumbent BPB)` with the one-sided 95 % lower bound above it.** At the only incumbent currently measured on this panel the absolute term binds. ⚠️ The 0.5 % term must be recomputed against the **same-run** incumbent before freezing; if that BPB were ever above 2.0 the relative term would bind instead. It is not above 2.0 now.

Second anchor, and the reason 0.005 is not the adoption bar: 0.010 is ~13× the only measured treatment effect in this programme — `SCO339_PAIRED_CE_KD_GATE_20261101.md:20` measured `−0.000753386338` BPB. A 0.010 BPB bar therefore demands an ordering effect large enough to be *visible*, not merely detectable (§6). Committing to 0.005 as the *adoption* threshold would commit to a comparison that cannot be afforded at the plausible seed SD (§5.5–5.6), so 0.005 is retained only as a **sensitivity row** and is *declared unresolvable at this budget*.

**These are proposed margins, not constants.** If the §5.7 pilot shows both variance components materially worse than the proxies used here, the margin must be **raised by re-preregistration before unblinding** — never lowered to manufacture a win.

**Secondary non-inferiority margin: `+0.005 BPB`.** The staged arm must not regress general-domain held-out BPB by more than 0.005 relative to integrated. That number is not new: it is the already-fixed gate value in `SCO339_PAIRED_CE_KD_GATE_20261101.md:23` ("the fixed −0.005 BPB teacher gate"), reused here for the same purpose `SCO301_HEALING_CURRICULUM_ABLATION.md:52` states — "declare success only if educational performance improves while general performance remains within a preregistered non-inferiority tolerance".

**Direction is pre-declared.** A negative Δ (integrated better) is a *result*, reported as such, and is not "the null". A |Δ| below the threshold with a lower bound that also excludes the threshold is reported as **UNRESOLVED**, not as a tie and not as adoption.

---

## 4. Secondary metrics (cannot rescue the primary)

`SPEC.md:34` requires generated-text qualities to be **scored separately**, and `LAUNCH_PLAN.md:98` requires factuality, unfamiliar wording, follow-ups, stopping, repetition and persona to be assessed **independently**. `SCO301_HEALING_CURRICULUM_ABLATION.md:52` adds EOS quality and basic response utility. None of these can convert an unresolved primary into an adoption.

| # | Metric | Definition | Predeclared rule |
|---|---|---|---|
| S1 | Coherence | blinded pairwise preference over identical held-out prompts, matched visible-byte and output limits, arm identity hidden | reported with its own interval; cannot rescue §3 |
| S2 | Relevance | blinded rubric: does the answer address the asked question | same |
| S3 | Factual accuracy | blinded check against the source-grounded claim in the prompt's fact family | same; a factual regression in either arm is flagged |
| S4 | Short constraints | instruction-following on length/format/scope-limited prompts | same |
| S5 | Repetition / collapse | median fraction of repeated emitted 4-token windows; sequences shorter than four tokens score **0**, not 1 | a collapse pattern is disqualifying regardless of BPB (`SCO339_PAIRED_CE_KD_GATE_20261101.md:28,62`) |
| S6 | Clean stopping | reached-native-EOS count and stop semantics in the deployed path | a mis-stop or role-token leak is a **hard failure** |
| S7 | Public-safe persona | persona consistency and public-safety on persona prompts | reported separately; persona is explicitly **not** a primary objective (`lightning16k_ce_control_owner_selection_v1.md:52`, "no persona evaluation" in the matched CE recipe) |

**Blinding and sequencing.** S1–S7 are scored from generated samples for **both arms, after** the primary metric is computed and recorded, so a favourable secondary cannot retro-fit the primary. `SPEC.md:34` additionally requires that actual accepted and rejected samples be preserved privately and that **the evaluation roles are never trained on** — that is a protocol violation, not a caveat.

**Host-versus-physical.** Any generated-text score produced on a host runtime is HOST evidence about text quality; `SPEC.md:35` and `LAUNCH_PLAN.md:98` both forbid promoting a HOST or synthetic-pipeline result to a claim about coherent PHYS N64 generation. No N64 execution is implied by this document.

---

## 5. Power estimate — ANALYTIC

**Evidence class: ANALYTIC throughout this section.** No model was trained, loaded or scored. The arithmetic is reproduced by two stdlib-only scripts whose receipts are recorded in §12 and whose SHA-256 values are given here:

| Receipt | What it holds | SHA-256 |
|---|---|---|
| `POWER_STAGED_VS_INTEGRATED_v1.json` (23,225 B) | `σ_doc` derivation, cross-check, docs-only and seeds-only tables, `(K,D)` power grid, GPU-hour extrapolation, Monte-Carlo arithmetic check | `7d608889d8c181eec135a6402d40a7b61a8093545060b56a3a31d7b47a663104` |
| `POWER_MATRIX_STAGED_VS_INTEGRATED_v1.json` (6,662 B) | minimal `(K, D ≤ 499)` combinations reaching ≥80 % power per proxy and δ, with runs and GPU-hours | `57b9eeb348d7b9d76b6613984b16fe7142b5075d6dc73889f10e73c2a26ffebe` |

Both live under `/Volumes/NVM/Tensor64-Private/working/overnight-sco627/0023ba1f-b22d-402b-91a2-d4c43c484e3f/` (private, not committed). Scripts: `power_staged_vs_integrated_v1.py` SHA-256 `e4eaff074c2225774a8586e3b79e3657eb5471172ca0e901adf739ef8078394f`, `power_matrix_staged_vs_integrated_v1.py`. Both are create-only (they refuse to overwrite an existing receipt) and both record `nothing_launched: true`.

**⚠️ The load-bearing assumption, stated plainly:** *the per-document paired variance of the staged-vs-integrated difference resembles the per-document paired variance of the CE-vs-KD difference measured in SCO-339.* That assumption is **not verified**, because staged vs integrated has never been scored on a held-out panel. §5.7 turns it into a cheap falsifiable pilot rather than a belief. Everything in §5 downstream of `σ_doc` inherits this assumption.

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
σ_doc           = se_used · √499 = 0.000596080502 × 22.338307904 = 0.013315430 BPB
```

`z = 1.959963985` is the two-sided 0.05 normal quantile and is consistent with the published interval; `√499 = 22.338307904`.

### 5.2 Independent cross-check of the same quantity

The 89.94 % figure is a second, independent estimator: if the paired bootstrap distribution were Gaussian, `P(KD better) = Φ(|Δ̂|/se)`.

```
z_from_fraction = Φ⁻¹(0.8994)            = 1.278140191
se_from_fraction = 0.000753386338 / 1.278140191 = 0.000589439518
σ_doc_fraction   = 0.000589439518 × 22.338307904 = 0.013167081 BPB
ratio            = 0.013315430 / 0.013167081    = 1.011267
```

The two estimators agree to **1.13 %**. The interval-derived value is the larger, so the **conservative 0.013315430 BPB is used everywhere below**. The near-agreement also supports treating the percentile interval as approximately `±1.96 SE`, which the normal-approximation variance model relies on.

### 5.3 The requirement the design must satisfy

For target power `1 − β = 0.80` (`z_β = 0.841621234`) and two-sided `α = 0.05` (`z_α = 1.959963985`), a design detects `δ` with 80 % power iff

```
Var(Δ̂) = σ²_seed/K + σ²_doc/(K·D)  ≤  δ² / (z_α + z_β)²
(z_α + z_β)² = (2.801585219)² = 7.848879739          [the "power factor"]
```

`K` is the number of **paired** seeds (each contributing one run of each arm, so `2K` training runs), `D` the held-out document count. `σ_seed` is the between-seed SD of the per-seed paired difference; `σ_doc` is the within-seed per-document paired SD of §5.1. Achieved power for any `(K, D, δ)` is `Φ(δ/se − z_α) + Φ(−δ/se − z_α)` with `se² = σ²_seed/K + σ²_doc/(K·D)`; the grid reproduces this closed form (§5.6 check).

*Model caveat, stated because it is borrowed:* this is a two-component variance model, i.e. a Gaussian seed effect plus document sampling noise. `PAIRED_KD_ANALYSIS_README.md:38` calls its own simulator a "hierarchical sensitivity model … not an empirical variance fit or a guarantee of calibrated rejection rates", and adds that a heavier-tailed seed effect at the same nominal SD would make matters worse. The model here is used the same way: a sensitivity frame, not a promise.

### 5.4 Documents needed if seed noise were zero (`σ_seed = 0`, `D`-limited)

`D = ⌈power_factor · σ²_doc / δ²⌉` (ANALYTIC, `σ²_doc = 0.00017730067`):

| δ (BPB) | Arithmetic | Documents |
|---|---:|---:|
| 0.002 | 7.848879739 × 0.00017730067 / 0.000004 = 347.90 | **348** |
| 0.005 | 7.848879739 × 0.00017730067 / 0.000025 = 55.66 | **56** |
| 0.010 | 7.848879739 × 0.00017730067 / 0.000100 = 13.92 | **14** |

At `K = 1`, detecting even δ = 0.002 needs only 348 documents. **Documents are not the binding constraint; seeds are.**

### 5.5 Seeds needed if held-out documents were free (`D → ∞`, seed-limited)

`K = ⌈power_factor · σ²_seed / δ²⌉` (ANALYTIC). Seed-SD values are **external proxies, not this comparison's measured variance** (`PAIRED_KD_ANALYSIS_README.md:40`):

| `σ_seed` proxy (BPB) | Origin | K at δ=0.002 | K at δ=0.005 | K at δ=0.010 |
|---|---:|---:|---:|---:|
| 0.00025 | one same-recipe pair, *fixed val* panel: 0.00036/√2 (`PAIRED_KD_ANALYSIS_README.md:40`) | 1 | 1 | 1 |
| 0.00725 | the same pair on *G1*: 0.01026/√2 (`PAIRED_KD_ANALYSIS_README.md:40`) | 104 | 17 | 5 |
| 0.008 | illustrative working value (`PAIRED_KD_ANALYSIS_README.md:40`) | 126 | 21 | 6 |
| 0.020 | adverse value (`PAIRED_KD_ANALYSIS_README.md:40`) | 785 | 126 | 32 |

The seed term dominates: at `D = 499`, `σ_seed = 0.008`, the seed term is `6.4e-5` against a document term of `0.00017730067/499 = 3.553e-7` — a factor of **180**. One seed's variance contribution therefore equals that of only `0.00017730067/0.000064 = 2.77` documents. **The seed count, not the panel size, is the design lever**, and a 499-document panel is already ~180× more precise than the seed term permits it to matter.

`PAIRED_KD_ANALYSIS_README.md:40` is explicit that both components are uncertain and that the correct response is to "re-estimate both variance components on an untouched CE repeated-seed pilot and update only a fresh preregistration BEFORE confirmation data access". §5.7 does exactly that.

### 5.6 Combined requirement, and why the planned two-seed horizon cannot decide

`SPEC.md:27` prescribes "two paired seeds at a meaningful matched horizon when resources permit". At `K = 2`, `D = 499`, and the working proxy `σ_seed = 0.008`:

```
se² = 0.008²/2 + 0.013315430²/(2 × 499) = 0.000032000000 + 0.000000177656 = 0.000032177656
se  = 0.0056725 BPB
δ/se at δ=0.010 = 1.7629 → power = Φ(1.7629 − 1.959964) + Φ(−1.7629 − 1.959964) ≈ 0.4220
```

Achieved power at the planned `K = 2, D = 499` design (`POWER_STAGED_VS_INTEGRATED_v1.json`, `planned_two_seed_power`):

| `σ_seed` proxy | δ = 0.002 | δ = 0.005 | δ = 0.010 |
|---|---:|---:|---:|
| 0.00025 (fixed-val pair) | 0.992 | 1.000 | 1.000 |
| 0.00725 (G1 pair) | 0.067 | 0.163 | 0.494 |
| 0.008 (working) | 0.064 | 0.143 | **0.422** |
| 0.020 (adverse) | 0.052 | 0.064 | 0.109 |

Under the two plausible seed proxies, a two-seed run at the 0.010 adoption margin has roughly a **42–49 % chance** of detecting a true effect of exactly that size. That is a coin flip, and it is not a decision. For orientation at `σ_seed = 0.008`: `K = 4` gives 0.703, `K = 5` gives 0.796, `K = 6` gives 0.863 and `K = 8` gives 0.941 at δ = 0.010; `K = 5` gives 0.867 under the G1 proxy.

**Minimal `(K, D)` reaching ≥80 % power with `D` capped at the existing 499-document panel** (`POWER_MATRIX_STAGED_VS_INTEGRATED_v1.json`; each row solves for the smallest `K` whose seed term still leaves room for `D ≤ 499`):

| `σ_seed` proxy | δ (BPB) | K seeds | D docs | power at (K, 499) | training runs (2K) | GPU-hours (§7) |
|---|---:|---:|---:|---:|---:|---:|
| 0.00025 | 0.002 | 1 | 397 | 0.872 | 2 | 3.77 |
| 0.00025 | 0.005 | 1 | 57 | 1.000 | 2 | 3.77 |
| 0.00025 | 0.010 | 1 | 14 | 1.000 | 2 | 3.77 |
| 0.00725 | 0.002 | 104 | 405 | 0.801 | 208 | 392.50 |
| 0.00725 | 0.005 | 17 | 112 | 0.809 | 34 | 64.16 |
| 0.00725 | 0.010 | 5 | 16 | 0.867 | 10 | 18.87 |
| 0.008 | 0.002 | 127 | 246 | 0.802 | 254 | 479.30 |
| 0.008 | 0.005 | 21 | 62 | 0.815 | 42 | 79.26 |
| 0.008 | 0.010 | 6 | 15 | 0.863 | 12 | 22.64 |
| 0.020 | 0.002 | 786 | 313 | 0.800 | 1 572 | 2 966.41 |
| 0.020 | 0.005 | 126 | 134 | 0.801 | 252 | 475.53 |
| 0.020 | 0.010 | 32 | 24 | 0.807 | 64 | 120.77 |

Three readings of that table matter more than the individual cells:

1. **`K = 1` is not a valid design.** It gives no between-seed variance and no seed-level sign-flip test; the minimum usable paired design is `K = 2`. `K = 1` rows are shown only to expose the `D`-limited arithmetic.
2. **Documents never bind.** At the smallest affordable `K` at δ = 0.010 the document requirement is 14–24, i.e. 3–5 % of the registered panel. Enlarging the panel beyond 499 is neither needed nor permitted as a post-hoc rescue.
3. **The `δ = 0.002` row is essentially free only under the fixed-val proxy**, which is the proxy least likely to describe an ordering treatment (`PAIRED_KD_ANALYSIS_README.md:40` states plainly that neither seed pair is a treatment SD). Under it `K = 2` already gives 0.992; under the working proxy the same question costs 479 GPU-hours.

**Monte Carlo check of the closed form** (normal seed effect, documents paired across seeds and fixed, 20,000 trials, RNG seed `20261101` — reused only so the check is reproducible; it is **not** a study bootstrap seed): at `K = 8, D = 499, δ = 0.010, σ_seed = 0.008` the simulated rejection rate is **0.9406** against the analytic **0.9413**, agreeing to **0.07 percentage points**. This is a check of the arithmetic, not evidence about staged vs integrated ordering.

### 5.7 What the power section forces

| Realised condition | Consequence for the design |
|---|---|
| `σ_seed ≈ 0.007–0.008` (the plausible case) | 6 seeds at δ = 0.010 gives 86 % power (12 runs, 22.6 GPU-h); 8 seeds gives 94 % (16 runs, 30.2 GPU-h) |
| `σ_seed ≈ 0.020` (adverse) | 32 seeds needed at δ = 0.010 (64 runs, 121 GPU-h); the margin is **not affordable**, so the correct outcome is *unresolved*, not a smaller sample |
| Documents | never binding; ≥ 14 needed, 499 registered for coverage and comparability |
| δ = 0.005 | 21 seeds at the working proxy (42 runs, 79 GPU-h); **declare unresolvable at this budget** and keep it as a sensitivity row only |
| planned `K = 2` | 42 % power at δ = 0.010 under the working proxy — **cannot decide** |

**Variance pilot (falsifiable, cheap, ordered correctly).** Because both variance components are uncertain (`PAIRED_KD_ANALYSIS_README.md:40`), this preregistration fixes — **now, before any comparison arm is seen** — the threshold, the statistical unit and the sample-size update rule, and then updates `K` and `D` from a **three-seed pilot on an admitted tuning DEV slice** (`PAIRED_KD_ANALYSIS_README.md:40` states the governing rule verbatim: "re-estimate both variance components on an untouched CE repeated-seed pilot and update only a fresh preregistration BEFORE confirmation data access"). Therefore:

1. Freeze this document (Lead).
2. Run the three-seed pilot on the **tuning DEV** slice only — 6 runs, both arms, same schedule/accounting.
3. Substitute the measured `σ̂_seed`, `σ̂_doc` into §5.3 and recompute `K`, `D`.
4. Re-issue the preregistration as a **new version** with the measured values; the earlier version is retained, not overwritten.
5. Only then score the untouched final EVAL panel, once.

If step 3 yields `K` unaffordable, the study stops at *unresolved* — **the pilot is allowed to shrink the claim, never to shrink the threshold.**

### 5.8 G2-B re-expression of the §7.2 verdict (ANALYTIC; DRAFT, nothing frozen)

§7.2's verdict was computed under the pre-reroute protocol (499-document panel, 1,526-update horizon at 1.8870 h/run, 10-seed scorer arithmetic). Under the G2-B bindings now in force, three inputs change and one does not:

| Input | Old protocol | G2-B binding | Source |
|---|---|---|---|
| Panel | 499 documents | 240 (P1 EVAL, SHA prefix `8345032b`) | `g2b_sft_design/PREREG.md:38`; P1 receipt |
| Run horizon | 1,526 updates / 1.8870 h/run | 22,900 + 1,280 updates / 29.9006 h/run | `PREREG.md:18,24` |
| Pilot checkpoint | "5M positions" | 5,000,000 distinct accepted supervised labels, saved at the first optimizer boundary where ≥5M distinct labels are consumed | `PREREG.md:26,61` |
| Scorer seed contract | 10-seed analytic model | K=2 only: `MODEL_SEEDS = (1996, 1997)`, any other seed rejected | `score_g2b.py:12,97-98` (bound via `d965a42b`) |

**Power re-expressed at D = 240, K = 2, δ = 0.010, working σ_seed = 0.008** (σ²_doc = 0.000177300676 still borrowed from §5.1 — no G2-B panel measurement exists yet, and re-estimating it on the G2-B panel is exactly what the pilot must supply):

```
se² = (σ_seed² + σ_doc²/240)/K = (6.4e-5 + 7.387528e-7)/2 = 0.000032369376
se  = 0.005689409 BPB   (equivalently se(K) = 0.008046036/√K)
δ/se = 1.75765 → power = Φ(1.75765 − 1.959964) + Φ(−1.75765 − 1.959964) ≈ 0.420
```

Essentially unchanged from 0.422 at D = 499: the verdict "a two-seed run is a coin flip and cannot decide" carries over verbatim. The per-seed seed:document variance ratio worsens from 180 (D = 499) to 86.6 (D = 240), but at these magnitudes the seed term dominates either way.

**Cost re-expressed at the G2-B run cost** (24,180 updates × 4.4517 s = 107,642.106 s = 29.900585 h/run; 28.32 h main + 1.58 h SFT):

| Design (G2-B run cost) | Runs | GPU-h | Power at δ = 0.010, D = 240 |
|---|---:|---:|---:|
| K=2 decisive (both arms) | 4 | 119.60 | ≈0.420 |
| K=5 | 10 | 299.01 | 0.794 |
| K=6 | 12 | 358.81 | 0.861 |
| K=8 | 16 | 478.41 | 0.940 |

**The old GO branch no longer holds.** §7.2's pilot outcome rule said: if measured σ̂_seed ≤ 0.004, then K=6 becomes affordable (22.6 GPU-h). At the G2-B run cost the same K=6 design is **358.81 GPU-h — ≈62 % of the 576 GPU-h theoretical maximum of an unshared 4090 over the remaining ≈24-day window through Nov 30 end, before any isolation or shared-use deduction**, and not buyable with the $92.14 remaining Runpod balance (no rate cited). The §7.2 recommendation therefore re-expresses as: **NO-GO for the decisive comparison unchanged; the variance-pilot GO stands but its horizon rebinds to the 5M-distinct-label milestone**, whose position crossing is data-dependent (chat label density in the T-26/T-39/T-40 manifests) until those manifests land — so the old single "2.83 GPU-h" pilot figure does not carry over, and the pilot cost must be re-priced from the bound manifests before launch. **Expected outcome without a Lead re-authorization of compute: UNRESOLVED-underpowered** (§10), not a smaller design.

**Internal inconsistency note (draft self-audit).** The §7 table row labelled "5M positions" (381 updates, 2.83 GPU-h for 6 runs) is actually 49,938,432 positions ≈ 50M; the true 5M-position checkpoint in the same scaling table is 38 updates / 4,980,736 positions / 0.0470 h per run (0.282 GPU-h for 6 runs). Under G2-B both are superseded by the label-count milestone above; the row is retained only for continuity with the old protocol arithmetic.

Nothing in this subsection is frozen. It is an ANALYTIC re-expression of §7.2 from the cited bindings, computed 2026-11-06, and it changes no threshold, no margin, and no launch gate.

---

## 6. What prior Tensor64 ablations predict about the effect size

`SCO-639` requires the effect size to be *predicted*, not assumed. Three existing results constrain it. None of them is a staged-vs-integrated measurement; that is precisely why §5 leans on a pilot.

| Prior | Measured / recorded value | Evidence class | What it implies for δ |
|---|---|---|---|
| **SCO-339 CE vs KD** — the closest existing matched student treatment on the same 499-document panel | `Δ̂ = −0.000753386338` BPB, 95 % CI `[−0.001920452412, +0.000414909978]`; **0 / 10,000** bootstrap draws met the fixed −0.005 gate (`SCO339_PAIRED_CE_KD_GATE_20261101.md:20,21,23`) | HOST (published host scoring) | The programme's only measured student treatment effect is **≈0.0008 BPB and indistinguishable from zero at 499 documents**. The interval width alone (±0.00117) shows that effects in this range are not resolvable at this design. |
| **SCO-301 teacher-healing curriculum ablation** — the closest existing *curriculum* treatment | No effect measured. The curriculum arms are **blocked** by fail-closed source qualification, and the document says do not launch the control (`SCO301_HEALING_CURRICULUM_ABLATION.md:40,44`) | ANALYTIC / protocol (no trained arm) | A curriculum-ordering prior **does not exist** in this programme. Nothing supports a large positive effect, and nothing rules one out. |
| **`lfm25` vocab-16K healing overlay** — a 100-update curriculum-adjacent intervention on the same panel | `1.84948` → `2.96475` BPB, i.e. **+1.11528 BPB worse** (`lfm25_vocab16k_heal_report_v1.md:144`) | HOST (published host scoring) | Curriculum-like interventions in this programme have produced a **large negative** effect. The magnitude prior is wide and asymmetric: a badly chosen schedule can cost ~1 BPB, so the downside is not negligible and the non-inferiority margin of §3 is doing real work. |

**Synthesis (ANALYTIC reading, clearly labelled as inference, not measurement).** `SCO-639` itself states the operative expectation: "An ordering effect is likely to be at least as small" as the SCO-339 result. Taking `|δ| ≈ 0.0008` BPB as the central prior and the working proxy `σ_seed = 0.008`:

```
K(δ = 0.0008, D = 499, σ_seed = 0.008):
  allowance = δ²/7.848879739 = 6.4e-7/7.848879739 = 8.1540e-8
  seed term per seed  = 6.4e-5
  K_min = (6.4e-5 + σ²_doc/499) / 8.1540e-8 = (6.4e-5 + 3.5531e-7)/8.1540e-8 = 789.2 → 790 seeds
```

790 paired seeds means **1,580 training runs** and **≈2,981 GPU-hours** of training time, i.e. roughly **124 GPU-days** on a single 4090. That is the arithmetic behind the recommendation in §7: **a decisive test of an effect the priors predict is not affordable, and a two-seed test of it is a coin flip (42 % power at δ = 0.010, ~6 % at δ = 0.002).**

Two things follow, and they are the substance of the recommendation:

1. **The adoption bar (§3) is deliberately far above the predicted effect.** Demanding 0.010 BPB means asking for a practically visible ordering effect, not the ~0.0008 BPB that the priors suggest. If staged ordering really does only 0.0008, **no affordable experiment will ever prove it**, and the honest answer is *unresolved — keep the incumbent integrated schedule*. §10 encodes that outcome.
2. **Only a pilot can replace this inference with a measurement.** Because the predicted effect and the seed noise are both uncertain, the cheapest informative action is not the comparison — it is measuring `σ̂_seed` and `σ̂_doc` for *this* treatment on a DEV slice (§5.7). That result is reusable even if the comparison is never run.

---

## 7. GPU-hours implied, and the go/no-go recommendation

### 7.1 Cost basis (HOST input, ANALYTIC extrapolation)

| Quantity | Value | Source / arithmetic |
|---|---:|---|
| Measured one eager optimizer step, 131,072 positions | 4.4517 s (29,443 positions/s) | HOST: `lightning16k_ce_control_owner_selection_v1.md:20`; receipt `/Volumes/NVM/Research/teacher-quant-frontier-20261027/lightning16k-globalmass-one-step/qitem-20261028154431-a450d353/profile02/supervisor_receipt.json` SHA-256 `0899a7a2f94485c518974249ab9a5171366ed8a33ab03d525088efc02179a251` |
| Updates per seed at the matched horizon | 1,526 | `lightning16k_ce_control_owner_selection_v1.md:52` |
| Positions per update | 131,072 (batch 32 × seq 256 × accum 16) | `lightning16k_ce_control_owner_selection_v1.md:52` |
| **Seconds per run** | 6793.29 | 1,526 × 4.4517 (ANALYTIC) |
| **Hours per run** | **1.8870** | 6793.29 / 3600 |

**Honest caveats on this basis.** `lightning16k_ce_control_owner_selection_v1.md:66` states explicitly that "full-seed wall time is UNMEASURED"; the profile above ran `compile=off` (`:20`) while the proposed matched schedule uses `compile model` (`:52`), so the real figure may be **better** than 1.887 h/run. It excludes data loading/prefetch, checkpointing, BPB evaluation, setup, admission and restart overhead, so it may also be **worse**. It is a planning number, not a promise, and it is not PHYS.

| Design | Training runs | GPU-hours | Arithmetic |
|---|---:|---:|---|
| Planned horizon, 2 paired seeds (`SPEC.md:27`) | 4 | **7.55** | 4 × 1.8870 |
| Three-seed variance pilot, full horizon | 6 | 11.32 | 6 × 1.8870 |
| Three-seed variance pilot, **5M positions** * | 6 | **2.83** | 6 × 0.471138 (381 updates at 4.4517 s) |
| Six seeds at δ = 0.010 | 12 | 22.64 | 12 × 1.8870 |
| Eight seeds at δ = 0.010 | 16 | 30.19 | 16 × 1.8870 |
| 21 seeds at δ = 0.005 | 42 | 79.26 | 42 × 1.8870 |
| 790 seeds at δ = 0.0008 (central prior) | 1,580 | **2 981** | 1,580 × 1.8870 |

Horizon scaling used for the pilot row (`POWER_STAGED_VS_INTEGRATED_v1.json`, `horizon_cost_scaling`): 1,526 updates ↔ 200,015,872 positions ↔ 1.8870 h; 381 updates ↔ 49,938,432 positions ↔ 0.4711 h; 38 updates ↔ 4,980,736 positions ↔ 0.0470 h. All three are the same measurement extrapolated linearly, so they inherit the caveats above.

*Label continuity: 381 updates = 49,938,432 positions ≈ 50M, not 5M; the true 5M-position checkpoint in the same scaling is 38 updates / 4,980,736 positions / 0.0470 h per run (0.282 GPU-h for 6 runs). Under G2-B this row is superseded by the 5,000,000-distinct-label milestone — see §5.8.

### 7.2 Recommendation: **NO-GO** for the decisive comparison at the planned horizon; **GO** for the variance pilot

**NO-GO — do not run the two-seed comparison as an adoption test.**
- Under the working seed proxy, `K = 2, D = 499` has **42 % power at δ = 0.010** and **14 % at δ = 0.005** (§5.6). A null result would be uninterpretable, and a positive result would need replication anyway. Spending **7.55 GPU-hours** to buy a coin flip is worse than spending **2.83 GPU-hours** to buy the number that tells us whether any affordable design exists.
- The predicted effect (~0.0008 BPB, §6) is **below the resolution of any affordable design**: 790 seeds / 2,981 GPU-hours / ~124 GPU-days at the working proxy. This is a `SPEC.md:27`-style "report the null" situation, not a reason to shrink the sample until something is significant.
- `SCO301_HEALING_CURRICULUM_ABLATION.md:44` already instructs "Do **not** launch the control now". The earlier reference to `SCO-302` remaining `blocked` on SCO-339 and SCO-309 is **dropped per SCO-864** (2026-11-05): both stale blockers are gone and SCO-302 is `in_progress` (§0). The live gates are now the G2-B freeze bindings, fresh admission/lease (P7) and the open decisions D1–D6. **Nothing here changes that either.**

**GO — three-seed variance pilot on the DEV slice, ≈2.83 GPU-hours.**
- 6 training runs at the 5M-position checkpoint (0.4711 h/run) is the cheapest way to falsify the load-bearing assumption of §5. It converts a borrowed `σ_doc` and two external `σ_seed` proxies into a measured pair for *this* treatment.
- It is explicitly **not** the confirmatory comparison: a three-seed look spends alpha 0 (`PAIRED_KD_ANALYSIS_README.md:32`), and it runs on the tuning DEV slice, never the EVAL panel (`PAIRED_KD_ANALYSIS_README.md:40`).
- Outcome rule, fixed now: if the measured `σ̂_seed` lands at or below ≈0.004 BPB, `K = 6 / δ = 0.010` becomes affordable (**22.6 GPU-hours**) and a re-preregistered comparison is worth running. If `σ̂_seed ≥ 0.008`, the comparison is **not affordable at this budget** and the study stops at *unresolved*, retaining the integrated schedule. If `σ̂_seed` is between, the Lead chooses with the arithmetic in front of them — not with the arms' results in front of them.

**What the pilot itself costs, restated exactly:** 6 runs × 0.471138 h/run = 2.827 GPU-hours, training only, excluding data build, cache, eval and setup. At the full 1,526-update horizon the same 6 runs cost 11.32 GPU-hours. The pilot should use the *smaller* horizon: it is measuring **variance components**, and the pilot's own job is to make the affordability call, not to test the effect.

---

## 8. Prerequisites still missing, with owning issue

The design can be frozen now; the inputs cannot. Each row must be owned and closed before a confirmatory run, and none of them is closed by this document.

| # | Prerequisite | Why it blocks | Owner |
|---|---|---|---|
| P1 | Admitted common source + teacher-cache snapshot | `SPEC.md:20`: a matched comparison cannot be claimed without it; the SCO-302 → SCO-309 dependency already exists | SCO-309 (Curriculum Data) |
| P2 | Qualified teacher targets from the evaluated 16K recipe | SCO-302 restack note (SCO-335): the comparison must start from an evaluated 16K recipe and a measured quality floor | SCO-339 / SCO-165 baseline |
| P3 | `approved_for_healing` educational + dialogue rows with disjoint inner-dev groups | `SCO301_HEALING_CURRICULUM_ABLATION.md:40,46`: authoring approval is insufficient; the arms are fail-closed without them | SCO-309 |
| P4 | Frozen arm manifests (pool SHA-256, ordering SHA-256, init seed) | acceptance item 1 of `SPEC.md:32`; §1 identity fields | this design's executing trainer |
| P5 | Seed contract for K > 2 — **confirmed against the bound G2-B scorer**: `score_g2b.py:12` binds `MODEL_SEEDS = (1996, 1997)`, `:97-98` rejects any other `model_seed`, `:166-167` gates on the both-seeds conjunction | applies to the G2-B protocol itself (bound via `d965a42b`), not only the old scorer; any K>2 extension must be a sealed v3 scorer + pre-unblinding seed manifest (§11 D6), never a change to the bound v1 files | scorer owner / Lead |
| P6 | Evaluation panel identity + role separation | must be the same 499 document SHA keys for both arms and never trained on (`SCO339_PAIRED_CE_KD_GATE_20261101.md:14`, `SPEC.md:34`) | scoring owner |
| P7 | Fresh admission / lease for any pilot | the pilot is a GPU job and needs fresh current admission; this document supplies no admission | WRX Lead |

P1–P3 were the same blockers recorded on SCO-302 while it was `blocked` by SCO-339 and SCO-309; both references are **dropped per SCO-864**, and P1 has since been delivered by SCO-873 (done, UNCLEAN — see §0). P5 is a real, previously documented gap rather than a design choice.

---

## 9. Stopping and abort rules

### 9.1 Abort the whole study (publish nothing as a comparison)

- Any §1 identity field differs between arms (pool, init, tokenizer, teacher targets, optimizer, cumulative positions, seeds).
- Cumulative supervised positions differ by more than `TOLERANCE = 0.005` of a span, or `verify_ordering` fails (`staged_integrated_schedule_v1.py:59,282`).
- The pool manifest or init SHA cannot be produced for one arm.
- The held-out panel differs between arms, or any evaluation role appears in training data.

### 9.2 Abort a single run (retain the failed attempt; do not silently retry)

- Non-finite loss or the finite-guard abort fires (`lightning16k_ce_control_owner_selection_v1.md:52`).
- Lease/admission loss, GPU2 disruption, or an unrelated job displaced.
- A checkpoint whose identity cannot be matched to its run.

A retried run replaces the aborted one **before** any result is shown; the aborted attempt is retained and reported.

### 9.3 Stopping rules

- **Pilot → stop if unaffordable.** If the measured `σ̂_seed ≥ 0.008` BPB, stop at *unresolved* (§7.2).
- **No interim looks.** A single-look design (§2); a mid-run peek that changes the decision voids the confirmatory claim.
- **One DEV slice, one EVAL scoring.** The EVAL panel is scored once, after the design is re-preregistered with measured variance (`PAIRED_KD_ANALYSIS_README.md:40`).
- **Sensitivity cannot be re-priced.** If the measured variance makes the margin unaffordable, the margin is **raised**, never the sample lowered.

---

## 10. Outcomes (staged is the candidate)

| Outcome | Condition | Action |
|---|---|---|
| **ADOPT_STAGED** | one-sided 95 % lower bound of `Δ` above `max(0.010, 0.5 % incumbent)` **and** S3/S4/S6 show no disqualifying regression **and** general-domain non-inferiority within 0.005 | staged becomes the candidate schedule for a separately-registered adoption decision (this study itself does not deploy) |
| **REJECT_STAGED** | upper bound of `Δ` below 0 **and** the interval excludes the adoption margin | keep the integrated schedule; staged is not revisited without new evidence |
| **UNRESOLVED — underpowered** | interval straddles the margin, or the measured `σ̂_seed` makes the required `K` unaffordable | **keep the incumbent integrated schedule** and record the affordability arithmetic; this is the expected outcome under the §6 prior |
| **UNRESOLVED — harmful** | `Δ` negative and the interval excludes 0, or S6 mis-stop / S3 collapse appears | keep the incumbent and flag the staged schedule as harmful at this horizon |
| **VOID** | any §9.1 condition | no comparison is published |

`SPEC.md:36` requires a *clear adoption decision or unresolved trade-off* to be returned to the Mission owner. `UNRESOLVED — underpowered` is such a return, not a failure to report.

---

## 11. Open decisions for the Lead (must be answered before freeze)

| # | Decision | Options | Cost of getting it wrong |
|---|---|---|---|
| D1 | Is `0.010 BPB` the right adoption margin, given the ~0.0008 BPB prior? | keep 0.010; or raise it; or declare the comparison permanently unresolvable | lowering it later to manufacture a win is a protocol violation |
| D2 | Is `0.005 BPB` the right general-domain non-inferiority margin? | reuse the SCO-339 gate value (`SCO339_PAIRED_CE_KD_GATE_20261101.md:23`) or set a task-specific one | an unset margin makes "no regression" unfalsifiable |
| D3 | Train from scratch or continue from existing checkpoints? | `SPEC.md:24`: continued education must **not** be described as a from-scratch claim; a from-scratch claim needs matched fresh initialization | mislabelling voids the claim |
| D4 | Which horizon: 5M-position coverage checkpoint (`TRAINING_HANDOFF.md:83`) or the 1,526-update matched horizon? | pilot at 5M; confirmatory at the matched horizon | mismatched horizons make the pilot's variance estimate inapplicable |
| D5 | Equal-step or equal-GPU-hour framing? | `PAIRED_KD_ANALYSIS_README.md:32`: only `equal_step` is confirmatory in v1; `equal_gpu_hour` is a separate descriptive family | conflating them fabricates a matched-budget claim |
| D6 | Who owns the seed-contract extension (P5)? | scorer owner extends, or a sealed v3 scorer | without it, `K ≥ 3` cannot be scored and the §7.2 GO is blocked |

**D6 recommendation (DRAFT, added 2026-11-06):** if the pilot (5M-distinct-label milestone, K=2, 4 runs ≈ 119.6 GPU-h) does not discriminate, authorize the minimal deterministic seed extension — a **sealed v3 scorer** taking a frozen seed tuple from a **pre-unblinding seed manifest**, one deterministic trajectory per (prompt, checkpoint, training seed) (matching the bound protocol, `score_g2b.py:178`), one DEV-selected checkpoint per seed (`score_g2b.py:131-132`), an all-seeds conjunction gate (`score_g2b.py:166-167`), stochastic seed arrays still excluded from the primary (`score_g2b.py:179`). Costs per §5.8: K=6 = 358.81 GPU-h, K=8 = 478.41 GPU-h at the G2-B run cost. Do **not** modify the bound `experiments/g2b_evaluation_v1/` files (MANIFEST-bound via `d965a42b`); the extension is a new sealed artifact, and the §7.2 affordability conclusion holds until the Lead answers.

---

## 12. Evidence register

All tracked artefacts were re-hashed at HEAD `f19038b7` on the Mac Pro checkout. Line citations are valid while these SHA-256 values hold.

| Path | SHA-256 | Used for |
|---|---|---|
| `experiments/teacher_transfer_v1/SCO339_PAIRED_CE_KD_GATE_20261101.md` | `de3300bd761c1e32850ef340a253ea91b09dac5f5d947735e1d2b0c3fa58e589` | §5.1 variance inputs (`:11,:14,:16,:20,:21,:22,:23`), §6 prior |
| `experiments/teacher_transfer_v1/SCO301_HEALING_CURRICULUM_ABLATION.md` | `a8a1e9e738a6c2c99423a3539ddee5ce376b290a53d32d7783822a8300492a73` | §6 prior arms (`:18`), fail-closed (`:40`), no-launch (`:44`), eval protocol (`:52`) |
| `experiments/teacher_transfer_v1/PAIRED_KD_ANALYSIS_README.md` | `d90f489973adf5ed97ba06e707d7a62148dd830753710aa9c886808156e7a2ee` | §2 test structure (`:26,:30`), alpha spending (`:32`), variance caveats + pilot rule (`:38,:40`) |
| `experiments/teacher_transfer_v1/lightning16k_ce_control_owner_selection_v1.md` | `e154f153fbf8355fe4afc06008d5f6158d039f11e6078536759b620291a57a5b` | §7 cost basis (`:20,:52`), wall-time caveat (`:66`) |
| `experiments/teacher_transfer_v1/lfm25_vocab16k_heal_report_v1.md` | `e657ee9bb5f65b90ccab9eb7c1388f04a51c26554f659bdeba3ac01194d373db` | §6 harmful-overlay prior (`:144`) |
| `experiments/convention_curriculum_v1/launch_plan_20261103/LAUNCH_PLAN.md` | `47cbde2443ce4c08cb0205aff7fbbd0c896cb3de72de841840e3c820579cf26a` | §1 ordering-only framing and secondary metrics (`:41,:98`) |
| `experiments/convention_curriculum_v1/TRAINING_HANDOFF.md` | `eef68a8f252abc10b8c69dde21a28aaa3d68bf2a9e05a29cc811361d044540b0` | §1 position accounting (`:83`) |
| `experiments/convention_curriculum_v1/staged_integrated_schedule_v1.py` | `a0d5571b12ddb709f4e8ccfe493cdf0a4e14e6bae8fcf1475b7f9bd4cfa1cce5` | §1 arm ordering/accounting (`:50,:51-59,:192,:282`) |
| `experiments/convention_curriculum_v1/test_staged_integrated_schedule_v1.py` | `f13c0b5ac36b6f669abb0e145b093ff7f1807f96f2a7196ba058106b6bd0542f` | acceptance item 1 coverage (`SPEC.md:32`) |
| `missions/lightning-teacher-match/slices/03-student-iterations/SPEC.md` | `58550fac7dfa9fec696d4991d020179c94432a317021fde298e3e9ab42f90ad1` | §1 identities and design contract (`:20,:24-27,:32,:34-36`) |
| `missions/headrank-english-tokenizer-20261103/study-v2/followups/PREREG_R128_R192_DRAFT_v1.md` | `dcb59368b10982653b8b40531281ab5ddff78e21fe3c9f49f23f410c969eb9f2` | §3 margin rule and house structure (`:76-86`) |
| `experiments/g2b_sft_design/PREREG.md` | `de72e069744dd19d0e5954ac70b57473dc92e390c6a32da380c36bef6d8f12e1` | §5.8 G2-B schedule/corpus/milestone binding (`:18,:24,:26,:28,:38,:61,:86,:116`); hashed at HEAD `7ed886a1` |
| `experiments/g2b_evaluation_v1/score_g2b.py` | `549193c70d04df471bd1a598f77caee8ef52cc7d0c3a200784c053b62014576d` | §5.8 / §8 P5 bound seed contract and primary protocol (`:12,:13-18,:97-98,:131-132,:166-167,:178-179`); matches `g2b_evaluation_v1/MANIFEST.sha256` (bound via `d965a42b`) |

**Private receipts (not committed; cited by SHA-256 above and in §5):**

| Path | SHA-256 |
|---|---|
| `/Volumes/NVM/Tensor64-Private/working/overnight-sco627/0023ba1f-b22d-402b-91a2-d4c43c484e3f/POWER_STAGED_VS_INTEGRATED_v1.json` | `7d608889d8c181eec135a6402d40a7b61a8093545060b56a3a31d7b47a663104` |
| `…/POWER_MATRIX_STAGED_VS_INTEGRATED_v1.json` | `57b9eeb348d7b9d76b6613984b16fe7142b5075d6dc73889f10e73c2a26ffebe` |
| `…/power_staged_vs_integrated_v1.py` | `e4eaff074c2225774a8586e3b79e3657eb5471172ca0e901adf739ef8078394f` |
| `/Volumes/NVM/Research/teacher-quant-frontier-20261027/lightning16k-globalmass-one-step/qitem-20261028154431-a450d353/profile02/supervisor_receipt.json` | `0899a7a2f94485c518974249ab9a5171366ed8a33ab03d525088efc02179a251` |

**Not cited / not used:** no external literature, no web source, no seller claim, no N64 or SC64 execution, no GPU job. No Paperclip state was mutated by this analysis; `SCO-302` is `in_progress` per the SCO-864 reopen (§0).

---

## 13. Acceptance check

| SCO-639 requirement | Where satisfied | Status |
|---|---|---|
| Matched identities list | §1 (14-row frozen identity table + accounting invariant) | PASS |
| Primary metric and statistical unit | §2 (held-out text BPB per original visible byte; paired document, seed as outer level) | PASS |
| Paired test | §2 (within-seed 10,000-resample paired bootstrap + exact seed-level sign flip + crossed bootstrap) | PASS |
| Per-document SD from the SCO-339 interval, arithmetic shown | §5.1 (half-widths, `se`, `σ_doc = 0.013315430`), independently cross-checked in §5.2 (1.13 % agreement) | PASS |
| docs × seeds for 80 % power at 0.002 / 0.005 / 0.010 | §5.4 (docs-only 348/56/14), §5.5 (seeds-only per proxy), §5.6 (minimal `(K, D ≤ 499)` matrix with power, runs and GPU-hours for all three deltas) | PASS |
| Secondary generated-text metrics, scored separately | §4 (coherence, relevance, factuality, constraints, repetition, stopping, persona; cannot rescue the primary) | PASS |
| Cited prior-ablations effect-size prediction | §6 (SCO-339 −0.000753; SCO-301 never launched/fail-closed; `lfm25` +1.11528 BPB adverse; explicit ANALYTIC synthesis) | PASS |
| Go/no-go with GPU-hours implied | §7 (NO-GO at the 2-seed horizon = 7.55 GPU-h for 42 % power; GO for a 6-run pilot = 2.83 GPU-h at 5M positions; affordability ladder to 2,981 GPU-h) | PASS |
| Every number cites `file:line` or shown ANALYTIC | §5.1–5.6 (formula + arithmetic per value), §7.1 (cost basis table with source column), §12 (SHA-256 register) | PASS |
| No invented literature | §12 "Not cited / not used" — every source is a Tensor64 artefact with a hash | PASS |
| Nothing launched | `nothing_launched: true` in both receipts; `SCO-302` status unchanged; CPU-only analysis | PASS |
| Header says DRAFT, not frozen | line 3 | PASS |
