> **SUPERSEDED IN PART 2026-11-24 19:2xZ — kept as evidence, do not cite its magnitudes.**
> tensor64-max re-measured this objective on the real 192-position KL harness
> (`web-runs/t64-b-q9020-lowrank-20261124/RESULT.md`). Two premises below are false in the pinned
> harness: `w5-format-probe/pebble25_mixed_alloc_probe.py` has `WIDTHS=(4,5,6,8)` so a 5-bit
> residual exists (equal bytes forces 6→5, not 6→4), and the rank-64 cap holds only at 8-bit
> factors (at 4-bit factors the cap is rank 95 in / 79 out). The **sign** survives — best
> equal-byte point is 1.776× W6 KL, and every point is dominated by the adopted λ=0.01 policy —
> but the magnitude here (~3.8×) is wrong. Closure text in `PLAN-25M-OPTIMIZATION.md` row 7 is
> corrected.

# RESULT — low-rank + quantized-residual split: a structural negative at equal bytes

Bead `b-q9020` (PLAN-25M-OPTIMIZATION step 7). Seat `tensor64-lead`, 2026-11-24.
Host CPU only. No GPU, console, SC64, ROM or N64 timing.

**Verdict: at equal bytes the split loses on 12 of 12 Mamba2 matrices, and the reason is
arithmetic, not a search miss. Do not spend the KL sweep.** The measured mechanism is that any
factor bytes force the residual from 6 bits to 4 bits, and at the largest rank that fits
(64 of 608) the low-rank part buys back only **18.4 % (median)** of the 4→6 bit error gap.
Parity needs 100 %. The one structural escape — sharing the basis across the six `in_proj`
matrices to amortise factor bytes — was also measured and also fails (§7): the optimal shared
basis at the largest affordable rank leaves 70 % of the energy in the 4-bit residual, because the
six subspaces are essentially orthogonal.

Receipts: `PEBBLE25_LOWRANK_PRESCREEN.json`, `PEBBLE25_LOWRANK_ERROR_PROXY.json`,
`PEBBLE25_BITWIDTH_LADDER.json`, `PEBBLE25_SHARED_BASIS_SCREEN.json`. Generators
`lowrank_spectrum_prescreen.py`, `lowrank_error_proxy.py`, `bitwidth_error_ladder.py`,
`shared_basis_screen.py`. Wall clock 82 s total.

## The proposal being priced

Store `W = U_r S_r V_rᵀ + R`, factors at reduced width, `R` quantized at a lower width, with the
whole thing fitting in no more bytes than plain GPTQ group-64 6-bit. The hope was that the
low-rank part carries the easy energy, so a cheaper residual suffices.

## 1. The spectrum is nearly flat (necessary condition fails first)

`PEBBLE25_LOWRANK_PRESCREEN.json`, exact SVD of the real checkpoint weights:

| matrix class | shape | r for 90 % energy | r for 99 % | E(r=64) | E(r=128) |
|---|---|---:|---:|---:|---:|
| `mixer.in_proj` (×6) | 2707×608 | 450–464 | 584–587 | 0.209–0.240 | 0.372–0.400 |
| `mixer.out_proj` (×6) | 608×1216 | 389–432 | 556–575 | 0.253–0.308 | 0.425–0.489 |

90 % of the energy needs ~430 of 608 directions. There is no low-dimensional structure to
exploit. (For contrast `blocks.3.wo` is genuinely low-rank: r90 = 46 — but that is the attention
output projection, not in step 7's scope, and it is already W8-protected.)

## 2. The byte arithmetic forces a 4-bit residual — it is an identity, not a tuning choice

Group-64, FP16 per-group scales, the existing harness convention:

    plain B6 = R·ceil(K/64)·64·6/8 + R·ceil(K/64)·2

That expression is **exactly** the cost of a 6-bit residual with no factors. So the moment the
split spends any bytes on factors, the residual must drop to 4 bits: the quantizer offers
{4, 6, 8} and there is no 5-bit option.

The rank axis also has group-64 scales, so factor storage jumps in 64-column blocks. For a
608-wide matrix at 8-bit factors:

| rank | groups | factor B | + 4-bit residual 920,380 B | fits in B6 = 1,353,500 B? |
|---:|---:|---:|---:|:--|
| 64 | 1 | 218,790 | 1,139,170 | yes (84.2 %) |
| 128 | 2 | 437,580 | 1,357,960 | **no** |

So the feasible rank is capped at 64 for every target. Every one of the 12 best splits lands on
rank 64 — the cap, not an optimum.

## 3. What the measured error says

Activation-weighted reconstruction error `‖(Wq−W)X‖_F / ‖WX‖_F`, the quantity GPTQ minimises,
`X` from the harness calibration set:

| tensor | plain 6 b | best split | plain 4 b | split vs 6 b | gap recovered |
|---|---:|---:|---:|---:|---:|
| `blocks.0.mixer.in_proj` | 0.01892 | 0.07002 | 0.07989 | +270 % | 16.2 % |
| `blocks.0.mixer.out_proj` | 0.01467 | 0.05252 | 0.06033 | +258 % | 17.1 % |
| `blocks.1.mixer.in_proj` | 0.01742 | 0.06505 | 0.07329 | +273 % | 14.8 % |
| `blocks.1.mixer.out_proj` | 0.01194 | 0.04099 | 0.04905 | +243 % | 21.7 % |
| `blocks.2.mixer.in_proj` | 0.01568 | 0.05727 | 0.06566 | +265 % | 16.8 % |
| `blocks.2.mixer.out_proj` | 0.00656 | 0.02738 | 0.03750 | +317 % | 32.7 % |
| `blocks.4.mixer.in_proj` | 0.01719 | 0.06180 | 0.07234 | +260 % | 19.1 % |
| `blocks.4.mixer.out_proj` | 0.01369 | 0.04543 | 0.05655 | +232 % | 26.0 % |
| `blocks.5.mixer.in_proj` | 0.01690 | 0.06205 | 0.07104 | +267 % | 16.6 % |
| `blocks.5.mixer.out_proj` | 0.01035 | 0.03455 | 0.04278 | +234 % | 25.4 % |
| `blocks.6.mixer.in_proj` | 0.01364 | 0.04962 | 0.05734 | +264 % | 17.7 % |
| `blocks.6.mixer.out_proj` | 0.01079 | 0.03554 | 0.04391 | +229 % | 25.3 % |

Median recovery of the 4→6 bit gap: **18.4 %** (range 14.8–32.7 %). Needed: 100 %.

Two details that close off the obvious objections:

* **The factors are not the problem.** 8-bit and fp16 factors give *bit-identical* error
  (0.07775 vs 0.07775 on the r=8 row). The loss is entirely the residual width. Making the
  factors cheaper cannot help.
* **The low-rank part does work, just far too little.** Error falls monotonically with rank
  (0.07775 at r=8 → 0.07002 at r=64) but the gradient is nearly flat because E(64) is only
  ~0.23. It buys 18 % of the gap; the byte cap forbids the rank that would buy the rest.

## 4. The KL question, answered from data already measured

I did not need a new KL run, and did not run one. `PEBBLE25_QUANT_SENSITIVITY.json` (the quality
run's own receipt, 72 calibration positions, FP32 baseline) already holds per-tensor
`single_4bit_calibration.mean_KL_bits` for these exact matrices:

| | mean KL |
|---|---:|
| sum of single-4bit mean KL over the 12 targets | **0.1006** |
| full-model W6-uniform, calibration | 0.0265 |
| full-model W6-uniform, evaluation | 0.0288 |
| full-model W4-uniform, calibration | 0.5045 |

Putting a 4-bit residual on those 12 matrices costs ~0.1006 KL by the sum of single-tensor
perturbations — about **3.8× the entire W6 model's KL budget**, from 12 of 21 matrices, and that
sum ignores interactions (which in a Mamba2 block are not obviously favourable). The split
recovers 18 % of the width gap, so it does not escape this.

Caveat stated plainly: summing single-tensor perturbations is an additivity approximation, not a
measured joint KL. It is used here only because the margin is 3.8× — an approximation this coarse
cannot change the sign.

## 5. Why this cannot be tuned into a win

The negative is not "we searched and found nothing". It is:

1. residual ∈ {4, 6} only, and 6 bits already consumes the whole budget ⇒ factors force 4 bits;
2. group-64 rank padding caps rank at 64 for a 608-wide matrix;
3. E(64) ≈ 0.23 on a spectrum that needs ~430 directions for 90 % energy;
4. ⇒ the split recovers ~18 % of a 4.2× error penalty.

To win, one of those has to change. A 5-bit residual would be tight but is not in the quantizer.
A shared basis across the six `in_proj` matrices is the one variant that would amortise factor
bytes 6× and could raise the effective rank — that is a *different* experiment, not a retune of
this one, and I flag it for step 7b rather than smuggling it in here.

## 6. What this means for the plan

* Step 7 as specified: **closed as a measured negative.** No KL sweep was run and none is
  warranted; the report says exactly that rather than dressing a proxy as the measurement.
* The byte-redirect idea ("drop these to 4 bits, spend the saving elsewhere") is already gated
  off by the settled criterion: W4 has 17 top-1 flips with worst margin 0.9867 > τ* = 0.5492,
  so any policy containing 4-bit Mamba2 projections fails the margin gate (step 5f).
* Candidate for **step 7b**: shared-basis low-rank across the six `in_proj` (and separately the
  six `out_proj`). Bounded test: principal-angle overlap between the per-matrix subspaces. If
  the shared basis is genuinely shared, rank per matrix can rise several-fold within the same
  bytes. If it is not, that is a second cheap negative and the idea is dead at the root.
  **Run, and it is a second negative — see §7.**

## 7. Step 7b: a shared basis does not rescue it (measured)

The only structural escape from §2's rank cap was to stop paying basis bytes six times. All six
`blocks.{0,1,2,4,5,6}.mixer.in_proj` read the same 608-dim residual stream, so they could share one
input-side basis `V` (608×r): `W_i ≈ Uᵢ Sᵢ Vᵀ + Rᵢ`, with `V` stored once. Charging `V` once at
8-bit and each `Uᵢ` at 8-bit with a 4-bit residual, against six plain-B6 matrices:

| shared rank | energy captured by shared basis | residual energy | bytes vs 6× plain B6 | fits? |
|---:|---:|---:|---:|:--|
| 64 | 0.1664 | 0.8336 | 0.817 | yes |
| 96 | 0.2359 | 0.7641 | 0.954 | yes |
| **128** | **0.3015** | **0.6985** | **0.954** | **yes (max)** |
| 160 | 0.3640 | 0.6360 | 1.091 | no |
| 256 | 0.5358 | 0.4642 | 1.228 | no |
| 384 | 0.7338 | 0.2662 | 1.502 | no |

Sharing does exactly what it was supposed to: the affordable basis rank goes from 64 to **128**
(the amortisation cancels the group-64 block penalty). But the shared basis is computed as the
top eigenvectors of `Σᵢ Wᵢᵀ Wᵢ`, i.e. the **optimal** shared input subspace — so 0.3015 is an
upper bound on any shared-basis scheme, not an estimate. The best affordable shared basis still
leaves **70 % of the group's energy in a 4-bit residual**, and even a rank-384 basis at 50 % over
budget reaches only 0.734, short of the ~0.9 region where a 4-bit residual could be justified.

**Why.** The pairwise top-64 subspace overlap between the six matrices sits at the random
baseline:

| | mean cos² over 15 pairs |
|---|---:|
| random expectation, 64 of 608 dims | 0.1053 |
| measured median | 0.1236 |
| measured mean | 0.1362 |
| measured max (layers 5↔6) | 0.2547 |

Only the two adjacent-layer pairs rise above chance (5↔6 at 0.2547, 4↔5 at 0.1873). These six
matrices are not projections of a common low-dimensional feature — they each use nearly the whole
608-dim input space, largely independently. That is the root cause of both negatives: there is no
shared structure to amortise, and no per-matrix structure to truncate.

**This closes the low-rank family for these matrices**, not just one configuration of it. Any
further low-rank attempt on the Mamba2 projections has to answer the same flat-spectrum,
orthogonal-subspace facts first.

## Not claimed

* no KL, argmax or gate statistic was measured here — §4 is an argument over a previous
  receipt's numbers, and §3 is a weight-error proxy, not the objective
* no assertion that activation-weighted error and KL rank the same for other operations
* no weight error → KL mapping, no claim that 18.4 % recovery implies any specific KL figure
* no hardware timing, throughput or PI implication whatsoever
* no claim about the attention `wo`/`wqkv` matrices, which are out of step 7's scope and
  W8-protected where the ledger pins them
* no claim that the shared-basis negative transfers to matrices with a different input width or a
  genuinely low-rank spectrum — it is measured on these twelve only
* the ~0.9 energy figure used to judge the shared basis in §7 is a stated heuristic, not a
  derived threshold; the decisive numbers there are the 0.3015 upper bound and the 0.105 baseline
  overlap, neither of which needs it
