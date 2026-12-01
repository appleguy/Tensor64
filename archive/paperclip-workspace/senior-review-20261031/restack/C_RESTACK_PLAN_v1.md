# Tensor64 restacked execution plan (SCO-335)

Applied 2026-11-01 02:57–02:58Z (2026-10-31 evening Pacific). Project and Goal structure is unchanged: Tensor64 keeps its five Goals. Two new Slices sit inside Tensor64 and one in the existing Agent Tool Intelligence & Efficiency project. No new Project or Goal was created. The full crosswalk is in `CROSSWALK_tensor64_restack_20261031.json`.

## Active slices, ranked

| Rank | Slice | Goal | Owner | Next action | Pass / fail | Resources | Dependencies |
|---|---|---|---|---|---|---|---|
| 1 | [SCO-339](https://Scotts-Mac-Pro.local/SCO/issues/SCO-339) Evaluate 16K CE/KD students | Matched student quality | Tensor64 Training | Run SCO-228's prepared evaluation on one 4090 | BPB with CIs on identical Stage A bytes; 40 generations scored; packed-path flip rate | 1× 4090 ≤4 h (not GPU2) | none |
| 2 | [SCO-292](https://Scotts-Mac-Pro.local/SCO/issues/SCO-292) Demo: trained text on console | N64 convention demo | Tensor64 Runtime | Export the best trained 8K CDB3 checkpoint and run 5×128 tokens on the console | 100% host-replay match; ≥1.0 committed tok/s; high-water ≤8,357,228 B | SC64 lock | none (P1) |
| 3 | [SCO-303](https://Scotts-Mac-Pro.local/SCO/issues/SCO-303) Memory fit by measurement | Matched student quality | Tensor64 Runtime | Champion-shaped synthetic ROM, ctx128/256, n=3 at fast PI | ≤8,357,228 B and ≤1,000 ms/token | SC64 lock, CPU builds | none (blocker SCO-283 removed) |
| 4 | [SCO-340](https://Scotts-Mac-Pro.local/SCO/issues/SCO-340) Packed ABI v2 | N64 execution and simulation | Tensor64 Runtime | Fix Q15 rounding and router tie rule; rerun SCO-173 audit on the CE checkpoint | Reproducers pass; greedy 20×64 tokens identical | CPU | none |
| 5 | [SCO-341](https://Scotts-Mac-Pro.local/SCO/issues/SCO-341) Calculator A/B | Agent Tool Intelligence | Model Research | 8-question suite, 2 arms × 2 repeats on Qwen Quality | ≥2/8 accuracy gain or ≥25% token cut | Mac Qwen slot, ≤32 runs | none |
| 6 | [SCO-301](https://Scotts-Mac-Pro.local/SCO/issues/SCO-301) 16K teacher qualification | Convention education | Tensor64 Training | Unchanged one-run authorization | As written | 1× 4090 + host gate | SCO-339 gate 1 + owner WRX decision |
| 7 | [SCO-309](https://Scotts-Mac-Pro.local/SCO/issues/SCO-309) Convention teacher targets | Convention education | Tensor64 Training | As written | As written | 4090 | as SCO-301 |
| 8 | [SCO-302](https://Scotts-Mac-Pro.local/SCO/issues/SCO-302) Staged vs blended | Matched student quality | Tensor64 Training | Prep only | As written | 2× 4090 | SCO-309, SCO-339 |
| low | [SCO-295](https://Scotts-Mac-Pro.local/SCO/issues/SCO-295), [SCO-296](https://Scotts-Mac-Pro.local/SCO/issues/SCO-296), [SCO-299](https://Scotts-Mac-Pro.local/SCO/issues/SCO-299) | — | Data / owner / Training | Unchanged | Unchanged | — | 295←309; 299 owner-gated |
| closed | [SCO-330](https://Scotts-Mac-Pro.local/SCO/issues/SCO-330) | — | — | Cancelled as superseded | — | — | — |

Runtime holds three slices. The two console slices serialize on the SC64 lock, and SCO-340 is CPU work that can run in between. Runtime picked SCO-303 first at 02:57Z. Either order is acceptable because neither depends on the other.

## Next 7 days (to 2026-11-07)

| Day | Work | Gate |
|---|---|---|
| 0–1 | SCO-339 evaluation; SCO-303 ROM build; SCO-341 A/B | — |
| 1–2 | SCO-292 P1 trained 8K text on console; SCO-303 physical n=3 | **G1 (SCO-292):** ≥1.0 committed tok/s and 100% replay match → hardware not binding. Incoherent on ≥3/5 prompts → quality is binding |
| 2–3 | SCO-339 decision | **G2 (SCO-339):** KD−CE ≤ −0.005 bits/byte → resume SCO-301/309; else defer teacher work. 16K within +2% of 8K → keep 16K; >5% worse → reopen tokenizer. Coherent <10/20 → extend the better arm toward 3B positions on the free 4090s |
| 3–5 | SCO-303 decision; SCO-340 ABI v2 | **G3 (SCO-303):** ≤8,357,228 B and ≤1,000 ms → champion geometry; 1,000–1,150 ms → measured levers; worse → dense 16K |
| 5–7 | SCO-292 phase 2 prep: export the better 16K student under ABI v2 | 7-day review 2026-11-07 |

## Next 30 days (to 2026-11-30)

1. **16K student on console** (SCO-292 phase 2): same acceptance as P1 with the 16K student. Requires G2 pass and SCO-340.
2. **Quality push for the demo** (SCO-302, plus SCO-301/309 only if G2 says KD helps): convention curriculum, persona, public-safe evaluation; extend the better arm. Gate: coherent ≥15/20 and factual ≥12/20 on the frozen public prompt set.
3. **Demo assembly** (SCO-292): VI text rendering (measured graphics interleave, L374), long-run durability with Sol N8's harness (SCO-180) over ≥1,024 tokens across context turnover. Gate: sustained ≥1.0 committed tok/s with zero corruption.
4. **Post-v1 lever study** (open only after (3)): dense-only M=2 verification replay (ANALYTIC ≈1.56 tok/s at 1.276 acceptance) and Opus D5 route-once-per-group for MoE.
5. **Tool rollout** (if SCO-341 passes): harness template change, one host or provider at a time.

## Goal and Project map, before → after

| Goal | Before (nonterminal) | After (nonterminal) |
|---|---|---|
| N64 convention demo | SCO-292 (in_review, Lead) | SCO-292 (todo, critical, Runtime) |
| Matched student quality and memory fit | SCO-335, SCO-330, SCO-303, SCO-302 | SCO-335 (in_review, owner), SCO-303 (Runtime, high), SCO-302 (+SCO-339 blocker), **SCO-339** (new); SCO-330 cancelled |
| Convention education and teacher data | SCO-301, SCO-309 (high), SCO-295, SCO-299 | same issues; SCO-301/309 medium; SCO-295/299 low |
| N64 execution and simulation | SCO-296 | SCO-296 (low), **SCO-340** (new) |
| N64 research knowledge | — | — |
| Agent Tool Intelligence & Efficiency (other project) | — | **SCO-341** (new, linked to SCO-325) |

## Proposed but not applied

- **Owner decision:** allow the teacher run on a 4090 while a WRX Lead model holds GPU2 (per-GPU sets), or keep host-wide exclusivity. Recommended: allow, with per-GPU lease plus RAM/E: floor checks.
- Claude subscription sign-in for the Tensor64 Lead, if the owner wants it back as owner.
- Push of Tensor64 main (`d22669a9` plus 272 other agents' local commits) is left to the repository's normal push owner.
