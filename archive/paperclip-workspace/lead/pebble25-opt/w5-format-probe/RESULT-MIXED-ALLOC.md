# RESULT — mixed per-matrix bit allocation at W5's byte count (`b-v2qma` step 5d)

Seat: `tensor64-lead` · 2026-11-24
Evidence class: **HOST-CPU quality measurement on the pinned 25M checkpoint.** No N64/RSP/PI/
ROM/SC64 execution and no timing claim of any kind. Wall-clock figures below are host CPU
seconds and appear only as cost, never as latency.
Artifacts: `PEBBLE25_MIXED_ALLOC.json` (search), `PEBBLE25_MIXED_ALLOC_CI.json` (paired
intervals), `pebble25_mixed_alloc_probe.py`, `pebble25_mixed_alloc_ci.py`.

## Verdict in three sentences

Mixed per-matrix allocation **does** sit below the uniform-width chord — by 13–36 % in mean KL
at one size — so the uniform-width curve is not the efficient frontier and "which width" was the
wrong question to be asking. It does **not** beat uniform W5 on KL at W5's byte count or fewer:
the cheapest mixed policy that improves on W5 costs **+1.57 % bytes** for **−19.39 %** mean KL.
And that same policy is **three argmaxes worse** than W5, so the criterion still decides the
recommended policy — this measurement makes that concrete instead of hypothetical. Run against
argmax directly (§6), the same search finds no improvement at all: uniform W5's count is
unreachable at W5's bytes and matching it costs +6.08 % bytes, so a top-1 criterion has **no
allocation lever**, while a KL criterion has a large one.

## Protocol

4/4 prompt split, fixed before the search ran:

* search = panel prompts 0, 2, 4, 6 → 96 positions, one anchor among them
* report = panel prompts 1, 3, 5, 7 → 96 positions, never seen by the search, one anchor among them
* objective = measured mean KL in bits + λ · (payload MB), coordinate descent over 21 matrices
  × {4, 5, 6, 8} bits, 563 evaluations, 641.6 s host CPU
* measurement harness is the Web lane's `pebble25_mixed_quant.py` unmodified
  (`score()`, `apply_variant()`, `policy_bytes()`, `teacher_cases()`, same pinned SHA and prompts)

The 4/4 split is the fix for the withdrawn attempt (§0). All four uniform widths reproduce the
published per-width means to ≤1.3e-6 relative, so the two halves are not a different measurement
apparatus from the earlier panel.

### 0. Withdrawn: the first allocation search

The first version searched against all 72 positions of the 3 GPTQ calibration prompts with no
held-out half. Search KL fell 3–8× while out-of-search KL moved ~5 % for +1.8 % bytes, and one λ
came out *worse* than uniform at *fewer* bytes. That run is **withdrawn** — a search that reports
its own training objective cannot distinguish allocation from memorisation. Every number in this
document is from the split protocol.

## 1. The measured points (96 held-out positions)

| policy | payload | mean KL | median | max KL | top-1 | cluster 95 % |
|---|---|---|---|---|---|---|
| uniform W4 | 13,453,800 B | 0.14981 | 0.13944 | 0.474 | 79/96 | [0.1265, 0.1845] |
| uniform W5 | 16,619,400 B | 0.042854 | 0.034879 | 0.209 | 89/96 | [0.03658, 0.04913] |
| uniform W6 | 19,785,000 B | 0.0097352 | 0.0080725 | 0.0594 | 91/96 | [0.008269, 0.01158] |
| uniform W8 | 26,116,200 B | 0.00056592 | 0.00042931 | 0.00353 | 95/96 | [0.0005116, 0.0006202] |
| mixed L=0.01 | 18,361,720 B | 0.015859 | 0.013874 | 0.0889 | 87/96 | [0.01416, 0.01756] |
| mixed L=0.03 | 16,880,520 B | 0.034544 | 0.029962 | 0.183 | 86/96 | [0.02758, 0.04232] |
| mixed L=0.08 | 14,435,016 B | 0.10156 | 0.096456 | 0.527 | 84/96 | [0.07938, 0.1237] |
| mixed L=0.2 | 13,617,640 B | 0.14435 | 0.11499 | 0.548 | 80/96 | [0.1193, 0.183] |

Intervals are prompt-cluster bootstraps (resample the 4 report prompts, keep all 24 positions
together, 10,000 resamples). With 4 clusters it is coarse and wide, and it is the one quoted;
the per-position bootstrap is optimistic because the 24 positions inside a prompt are not
exchangeable and it is not used for any claim here.

**These KL values are only comparable within this table.** The report half is systematically
easier than the published 192-position panel — report/full mean-KL ratios are 0.678 (W4),
0.801 (W5), 0.896 (W6), 0.824 (W8) — because prompt composition differs. So mixed L=0.03's
0.0345 is *not* an improvement on the published W5 panel figure of 0.0535, and must not be
quoted as one. The comparison that is legitimate is mixed-vs-uniform *on the same half*.

## 2. The uniform-width curve is not the frontier

Interpolating linearly in bytes between the two uniform widths that straddle each mixed point:

| mixed policy | bytes | measured KL | chord KL | below chord |
|---|---|---|---|---|
| L=0.01 | 18.362 MB | 0.0158593 | 0.0246255 | **35.6 %** |
| L=0.03 | 16.881 MB | 0.0345436 | 0.0401218 | **13.9 %** |
| L=0.08 | 14.435 MB | 0.101562 | 0.116658 | **12.9 %** |
| L=0.2 | 13.618 MB | 0.144348 | 0.144275 | −0.1 % (on the chord) |

Three of four sit materially below the chord and the fourth sits on it, which is what a working
allocator should look like — at high λ it runs out of structure to exploit and degenerates to the
uniform answer. This is a statement about the observed 4-point grid, **not** a convexity proof:
mean KL need not be linear in bytes, so "below the chord" establishes that uniform widths no
longer dominate these points, not that any point here is optimal.

## 3. Does anything beat uniform W5 at ≤16.619 MB? No.

| comparison | Δbytes | Δmean KL | Δmax KL | Δtop-1 |
|---|---|---|---|---|
| L=0.03 vs W5 | **+1.57 %** | **−19.39 %** | −12.2 % | **−3** (86 vs 89) |
| L=0.01 vs W5 | +10.48 % | −62.99 % | −57.4 % | **−2** (87 vs 89) |
| L=0.08 vs W4 | +7.29 % | −32.21 % | +11.1 % | +5 (84 vs 79) |
| L=0.01 vs W6 | −7.19 % | +62.91 % | +49.7 % | −4 (87 vs 91) |

Paired on the same 96 positions, L=0.03 vs W5: mean ΔKL −0.0083101 bits, position bootstrap
[−0.01281, −0.003899], cluster bootstrap [−0.009578, −0.006375], 69 of 96 positions better. The
KL improvement is not noise, and it is not large.

So the honest reading of the frontier is narrow: **at W5's byte count plus 1.6 %, mean KL falls
19 % and worst-position KL falls 12 %** — and L=0.01 buys 63 % lower mean KL for 10.5 % more
bytes. Both are real, both are single-digit-to-low-double-digit percentages, and neither is a
transformation.

## 4. The part that matters for the acceptance criterion: KL and top-1 point opposite ways

L=0.03 is *better* than uniform W5 on mean KL, better on median KL, better on the worst position,
and *worse* on argmax agreement. L=0.01 is better on KL by 63 % and still has **two fewer**
argmax matches than W5.

This is the third independent instance of the same divergence in this lane, and the sharpest,
because it is not two different widths being compared — it is one policy, one bit budget, and two
metrics that rank it on opposite sides of the baseline.

Consequence for `b-v2qma` step 6, stated as plainly as it can be:

* **If the criterion is a KL bound**, the uniform-width table is not the search space, mixed
  allocation wins, and the plan's answer becomes an allocation not a width. W5 + 1.6 % bytes buys
  19 % of the KL budget, which may be exactly the trade a KL criterion wants.
* **If the criterion is top-1 or token agreement**, the allocations in this table do not help:
  they were chosen to minimise KL and they lose argmaxes versus uniform at every size that
  matters, so the uniform ladder (W5 89/96 → W6 91/96 → W8 95/96) is what this measurement
  supports, with W6 the honest step up from W5 at +19.0 % bytes.

That limit was the one thing this table could not settle, so it was settled separately: §6 runs the
same search against `misses + λ·MB` and finds **no** policy at or below W5's bytes reaching W5's
argmax count. A top-1 criterion therefore has no allocation lever here — not "the lever is small",
but "the search cannot find one" — while the KL criterion has a large one.

Neither criterion is mine to choose. What this measurement removes is the option of choosing
later: the two criteria now prescribe *different policies at the same byte count*, so the
decision has a price on both sides.

## 5. Structural direction (feeds step 7, which is blocked on Web quota)

The allocations are not a sensitivity ranking — coordinate descent from a uniform start is a
local search — but the direction is stable across λ and worth handing to step 7:

* `blocks.3.wo.weight` drops to **4 bits at the first λ** and never comes back. Cheapest matrix
  per byte by a clear margin.
* `blocks.3.wqkv.weight` and `wte.weight` hold **6 bits** until λ=0.08 and are the last to give
  way. Most expensive per byte.
* mixer `in_proj` settles at 5 early; mixer `out_proj` and the MLP `fc1`/`fc2` sit in between and
  their assignment *wobbles between λ values* (out_proj is 6 at λ=0.01 and 4/5/6 at λ=0.03),
  which is direct evidence the objective is flat along that direction rather than a ranking.

The wobble is a finding, not a defect: it says per-matrix width is close to exhausted as a lever
past this point, and the remaining gain has to come from reducing the matrices themselves — which
is what step 7 does. Mixed allocation and structural reduction compose (different widths *and*
smaller matrices); this measurement prices the first half so step 7 does not start blind.

## 6. The top-1 control: same search space, other objective

§4 could only say that *KL-chosen* allocations lose argmaxes, which is not the same claim as "no
allocation helps a top-1 criterion". `pebble25_alloc_top1.py` closes that by running the identical
search — same 21 matrices, same {4,5,6,8}, same 4/4 split, same harness, 377 evaluations — against

    misses + λ · payload_MB          (λ in misses per MB)

started from uniform W5 rather than W4, over λ ∈ {0.05, 0.2, 0.5, 2.0}. Uniform reproduction
guard on this run: all four widths reproduce the receipt's held-out argmax count **and** KL before
the search starts, so it is the same apparatus as every table above.

| λ (misses/MB) | payload | top-1 | KL | Δbytes vs W5 | Δtop-1 |
|---|---|---|---|---|---|
| 0.05, 0.2, 0.5 (identical outcome) | 17,629,800 B | 89/96 | 0.0332296 | **+6.080 %** | ±0 |
| 2.0 | 16,651,912 B | 88/96 | 0.0514774 | +0.196 % | −1 |

**The answer to the predeclared question is NO: no policy at or below W5's 16,619,400 B reaches
W5's 89/96.** The closest the search can get is +0.196 % bytes for one fewer argmax, and the
cheapest point that merely *matches* W5's count costs +6.08 % bytes — which makes it strictly
dominated by uniform W5 on the criterion it was optimised for.

Three of four λ converged to the *same* allocation (1×4-bit, 15×5-bit, 4×6-bit, 1×8-bit), which
says the byte penalty never binds in that range: accuracy saturates at 6 search-half misses and
further byte reduction is rejected until λ=2.0 is large enough to buy a miss back. That is a flat
optimum, not a search failure.

**The finding is the asymmetry between the two objectives, not either number alone.** In the same
space, with comparable evaluation counts:

* optimising **KL** found improvements worth 13–36 % of the chord, including −19.39 % at +1.57 %
  bytes over W5, and the allocator never degenerated to uniform;
* optimising **top-1** found essentially nothing: it could not reach W5's count at W5's bytes, and
  matching the count cost 6 % more bytes.

So whether mixed allocation is a lever at all is *criterion-dependent*, which is a stronger and
more decision-relevant statement than "W5 is good" or "mixed is good".

This also closes a loop with `b-tx1ci` branch B. There, argmax over 8 greedy steps turned out to be
a weak *detector* of SSM state corruption — perturbations needed 30–100 % of state RMS before a
single argmax moved, while the full-prefix logit comparison caught 0.1 %. Here the same weakness
appears from the quality side: the 89/96 point has **22.46 % lower mean KL than W5** and is still
byte-dominated by it. Argmax agreement is a coarse, nearly flat function of distributional
distance on this model, which is why it is a poor objective to optimise against and why the KL
search found structure that the top-1 search could not see. Two independent measurements, one
conclusion.

Reading limits that matter here: 96 held-out positions make one argmax worth 1.04 %, so 88-vs-89
is a single position and is **not** evidence of a real quality difference. The claim is that the
search cannot *find* an improvement on the count while it easily finds large KL improvements —
an asymmetry in what is reachable, not a significance claim about one position. Coordinate
descent remains local, and λ=0.05/0.2/0.5 landing on one point is a flat optimum, not a proof
that no better point exists at those byte budgets.

## 7. The owner's gate, evaluated (step 5f)

The owner settled the criterion on 2026-11-24: pass/fail is **"never changes a confident
choice"** (margin-gated top-1, Round 1 reference *W5 passes, W4 fails*), and mean KL is the
**optimisation objective** for per-matrix allocation. A mixed policy qualifies if it passes the
gate. Steps 5d and 5e ran before that gate existed, so neither was ever tested against it —
5d chose on KL and only *reported* argmax count, and raw argmax count is not the gate (it counts
coin flips where FP32 itself has no preference).

`pebble25_gate_eval.py` does not guess the margin threshold. For one position let
`m = logit[FP32 top1] - logit[FP32 top2]`, and call a flip at that position a gate violation. At
threshold τ a policy fails iff any violation has `m >= τ`, so **a policy passes at τ iff τ exceeds
the largest margin among its flips**. Each policy therefore collapses to one number, and "W5 passes,
W4 fails" is exactly the statement `max_flip(W5) < max_flip(W4)`. The strictest threshold consistent
with Round 1 is `τ* = nextafter(max_flip(W5), +inf)`.

Half discipline: mixed policies were chosen on prompts 0,2,4,6, so their gate is measured on the
held-out half 1,3,5,7 only. Uniform widths are measured on both halves.

| policy | flips / 96 | worst flip margin | gate at τ*=0.549 | payload | Δbytes vs W5 | ΔKL vs W5 | s/token¹ | tok/s¹ |
|---|---|---|---|---|---|---|---|---|
| W8 | 1 | 0.0015 | pass | 26,116,200 B | +57.1 % | −98.7 % | — | — |
| W6 | 5 | 0.2138 | pass | 19,785,000 B | +19.0 % | −77.3 % | 0.970174² | 1.031 |
| **W5 uniform** | 7 | **0.5492** | **pass (defines τ*)** | 16,619,400 B | — | — | 0.671911 | 1.488 |
| **KL λ=0.03** | 7 | **0.5492** | **pass** | **16,880,520 B** | **+1.571 %** | **−19.39 %** | **0.685324** | **1.459** |
| KL λ=0.01 | 7 | 0.5492 | pass | 18,361,720 B | +10.484 % | −62.99 % | 0.761408 | 1.313 |
| top-1 λ=0.05 | 7 | 0.5492 | pass | 17,629,800 B | +6.080 % | −22.46 % | 0.723812 | 1.382 |
| top-1 λ=2.0 | 7 | 0.5492 | pass | 16,651,912 B | +0.196 % | **+20.12 %** | 0.673581 | 1.485 |
| KL λ=0.08 | — | 0.6618 | **fail** | 14,435,016 B | −13.144 % | +137.0 % | — | — |
| KL λ=0.2 | — | 1.2533 | **fail** | 13,617,640 B | −18.062 % | +236.8 % | — | — |
| W4 | 17 | 0.9867 | **fail** | 13,453,800 B | −19.0 % | +249.6 % | — | — |

¹ PI-bound delta on the W5 all-slimmed frontier (SSM F16, KV INT8, conv F16), state terms held
fixed: `0.671911 + (payload − 16,619,400)/19,467,979`. Arithmetic, not a measurement. ² W6 is the
budget receipt's own ledger with different state terms, so it is not on the same basis as the rows
above it.

**The owner's example qualifies, and it is the cheapest policy that does.** KL λ=0.03 — W5 +1.571 %
bytes for −19.39 % mean KL — passes at τ*, and it does so **at every threshold in the entire
Round-1-consistent interval**, because its worst flip is W5's own worst flip (0.5492, the same
position). That robustness matters: it means the recommendation does not depend on picking a
particular τ inside the interval the data allows.

**λ=0.08 is the interesting near-miss.** It is 13.1 % *smaller* than W5 and fails only for
τ ≤ 0.6618, i.e. it passes on part of the owner-consistent interval and fails on the rest. So a
cheaper policy exists whose admissibility depends on where in the interval τ actually sits. Since
that θ is the owner's to set and Round 1 does not pin it, λ=0.08 is reported but not recommended.

**top-1 λ=2.0 is dominated by uniform W5** and drops out: it is +0.196 % bytes *and* +20.1 % KL, so
W5 is smaller and better on both axes. That is the same conclusion as §6 reached from the other
end — an allocation optimised for raw argmax picks up bytes without buying quality.

**At or below W5's bytes, no gate-qualifying policy improves KL.** λ=0.08 (−13.1 %) and λ=0.2
(−18.1 %) are the only policies under W5 and both fail the gate; top-1 λ=2.0 is above W5 and worse.
So the byte ceiling decides between two defensible answers:

* if the latency target allows **+1.57 % bytes** (+13.4 ms/token; 0.685324 s = 1.459 tok/s,
  31.5 % slack at 1 tok/s) → **KL λ=0.03**, −19.39 % KL;
* if KL is king and **+10.5 % bytes** is acceptable (0.761408 s = 1.313 tok/s, 23.9 % slack) →
  **KL λ=0.01**, −62.99 % KL;
* if the byte count may not exceed 16,619,400 B → **uniform W5** stands.

### The limitation that has to travel with this

The premise does **not** reproduce on the full 192-position panel. There, W5 and W4 share the same
worst flip margin — 1.586075782775879, one position — so every τ that lets W5 pass also lets W4
pass, and **no threshold separates them**. The Round-1 statement "W5 passes, W4 fails" is therefore
a property of the 96-position held-out half (interval 0.5492 → 0.9867), not of the full panel.

That is a real limit on the gate as a *ranking* device: at n=96–192 a single position sets the
statistic, so which widths the gate separates depends on which prompts are in the panel. It does
not weaken the acceptance verdict for λ=0.03, which passes across the whole interval on either
reading, but it does mean the gate should be used as a *filter at a stated τ* rather than as
evidence that one width is better than a neighbour. For plain-language scale: τ* = 0.549 nats is a
FP32 logit gap, so FP32 preferred its top-1 over its top-2 at `e^0.549 = 1.73:1` odds — the gate
forbids reordering anything FP32 preferred by more than about 1.7:1. (It is *not* a "63 % top-1
probability": over 30k logits the top-1 probability is set by the whole distribution, not by the
top-two gap.)

## 8. Cost



563 evaluations, **641.6 s** host CPU for search; 111.2 s for the paired re-measure with references.
No GPU, console, SC64, ROM, admission, weight download or infrastructure change.

## 9. The chosen policy on the published 192-position panel (2026-11-24, `PEBBLE25_CHOSEN_POLICY_192.json`)

Sections 1–7 measure mixed policies on the report half only, because the allocation search saw
prompts 0/2/4/6 and a held-out estimate must not reuse them. That is right for the verdict and
wrong for the owner's report: the owner was given "W5 + 1.571 % bytes, −19.39 % KL", and −19.39 %
is a half-panel ratio that cannot be quoted next to W5's published **5.3529e-2**, which is a
192-position number. This section supplies the like-for-like figure. Same 8 prompts, same 192
aligned positions, same `kl_bits`, same quantizer and calibration, measured in one run alongside
the four uniform widths that produce the published anchors (which reproduce 4/4 exactly).

| policy | KL (192 pos) | argmax /192 | worst top-1 flip margin | payload B | s/token (ledger) | π_B/token |
|---|---:|---:|---:|---:|---:|---:|
| W8 | 6.8698e-4 | 190 | 0.007624 | 26,116,200 | 1.160595 | 22,594,432 |
| W6 | 1.08675e-2 | 181 | 0.542879 | 19,785,000 | 0.834565 | 16,247,296 |
| **W5** (current byte floor) | **5.35289e-2** | **171** | **1.586076** | **16,619,400** | **0.671911** | **13,080,752** |
| **KL λ=0.03** (fallback) | **4.05745e-2** | 170 | 1.224120 | 16,880,520 | **0.685157** | 13,338,624 |
| **KL λ=0.01** (**adopted**) | **1.76153e-2** | **175** | 0.549170 | 18,361,720 | **0.761267** | 14,820,336 |
| W4 | 2.21019e-1 | 149 | 1.586076 | 13,453,800 | 0.509426 | 9,917,504 |

Identity control exact (KL 0.0, 192/192). Verifier `check_chosen_policy_192.py`: **PASS 24/24,
5/5 negative controls**, each control failing exactly its intended check.

The `s/token` column is now the **exact ledger price**, not a byte extrapolation — see §10,
which corrects an approximation in the first version of this table. Every figure in the table
reproduces `PEBBLE25_PI_FRONTIER.json`'s all-slimmed rows exactly for the uniform widths.

**Adopted policy (2026-11-24):** the lead, on owner-delegated authority (message `gc-wisp-o112gs`),
selected **λ=0.01** — best KL among the four policies that pass the gate at τ* on the held-out half,
and above 1 tok/s — with λ=0.03 retained as the fallback. Decision record
`PEBBLE25_POLICY_DECISION.json`. The "recommended"/"alternate" wording above was this seat's
pre-decision framing and is superseded; every measurement in this table is unchanged.

Three things this settles that the half-panel numbers could not:

**1. In the published units the recommended policy reads *better*, not worse.**
λ=0.03 is **−24.20 % KL** against W5 on this panel (4.05745e-2 vs 5.35289e-2), not the −19.39 %
the half-panel ratio gave. The held-out figure stays the honest generalisation estimate; the full
panel is the number that can sit beside the anchors. Do not average them and do not quote either
one as the other.

**2. At τ\* neither W5 nor λ=0.03 passes on the full panel — and that is a property of the panel,
not of the policies.** W5's worst full-panel flip is 1.586076, the single search-half position it
shares with W4 (§7's caveat, now quantified). So "W5 passes, W4 fails" is a *report-half* property:
on the 192 positions even W5 fails at τ\*=0.54917. What survives on both panels is the ordering of
gate margins, and there the recommended policy is **not worse than the width it improves on**:
report half equal (both 0.54917, same position — worse by nothing), full panel strictly better
(1.224120 vs 1.586076). Under any τ in (1.2241, 1.5861] λ=0.03 passes where uniform W5 fails. A
policy cannot be faulted on the gate for being less bad at it than the incumbent.

**3. λ=0.01 is the only measured policy that passes τ\* on both halves**, and it also improves
argmax: 175/192 against W5's 171, at +10.484 % bytes, −67.09 % KL (full panel) and 0.761408 s/token.
Its worst flip is W5's own position, so it inherits W5's gate status exactly and adds 4 argmaxes.
If the criterion must hold on the whole panel rather than one half, this is the admissible point;
if 16.6 MB is a hard byte ceiling, λ=0.03 is the admissible point and it costs one argmax.

So the frontier the owner should see has **two** admissible mixed points, not one, and the choice
between them is a byte budget, not a gate result.

Method note, because it changed a number: the first draft of the measurement script hardcoded
τ\*=0.5491704940795898 — W5's margin itself, one ulp *below* the derived nextafter. That turned
λ=0.01's worst full-panel flip (exactly W5's margin) into a spurious gate FAIL in the first run.
The verifier's derived-value check caught it; τ\* is now re-derived from `PEBBLE25_GATE.json`'s
premise instead of restated, and the receipt records the basis. No other number moved.

## 10. Correction: the s/token column was a byte extrapolation, not the ledger price (2026-11-24)

n64-console's state-frontier correction reported a price rule worth carrying: *a step costs its
bytes plus the pin flip it triggers, not its bytes.* For the state ladder a 16,384 B addition
moved the RDRAM pin set and cost 2.651 ms, about 3× its byte price. Applied to my own numbers,
my s/token column had the same defect in weaker form.

**The defect.** I quoted `s/token = 0.671911 + (payload_B − 16,619,400)/19,467,979.068`, which
assumes `Δπ = Δpayload`. The roofline does not work that way:

    payload = code_total + scales_B
    cap     = RDRAM − (non-scale fixed terms + scales_B)
    pin     = exact all-or-nothing knapsack over the 21 matrices, cap
    π_B     = (code_total − pinned_saved) + KV + conv + embed_row(bits of wte)

A per-matrix bit allocation moves `scales_B` (so the cap moves), moves `embed_row` (wte is one of
the 21 matrices), and can flip which matrices are pinned. The pin saving is worth hundreds of KB,
so the jump is discrete.

**What it actually was.** I re-priced every policy with the ledger's own functions
(`pebble25_policy_ledger_price.py`), after reproducing all four uniform all-slimmed rows exactly
(`PEBBLE25_PI_FRONTIER.json`: W4/W5/W6/W8 π_B and seconds to 1e-15). The pin set changes for
**4 of 4** mixed policies — λ=0.03 pins six matrices where uniform W5 pins five, and `wte.weight`
enters the set — so the invariance assumption was false. The net effect is small because the pin
absorbs most of the byte delta:

| policy | payload B | π_B/token | exact s/token | linear s/token | error |
|---|---:|---:|---:|---:|---:|
| W8 | 26,116,200 | 22,594,432 | 1.160595 | 1.159728 | −0.87 ms |
| W6 | 19,785,000 | 16,247,296 | 0.834565 | 0.834517 | −0.05 ms |
| W5 | 16,619,400 | 13,080,752 | 0.671911 | 0.671911 | 0.00 ms |
| λ=0.03 | 16,880,520 | 13,338,624 | **0.685157** | 0.685324 | +0.17 ms |
| λ=0.01 | 18,361,720 | 14,820,336 | **0.761267** | 0.761408 | +0.14 ms |
| W4 | 13,453,800 | 9,917,504 | 0.509426 | 0.509306 | −0.12 ms |

**What changes in the record and what does not.** Every KL, argmax and gate number is unchanged —
none of them came from this column. The s/token figures move by at most 0.87 ms (W8, where the
payload is farthest from W5); the two recommended policies move by 0.17 and 0.14 ms, i.e. the
linear form *overstated* their cost by 0.02 %. Ordering, the 1 tok/s margin (1.459 vs 1.313 tok/s)
and the byte-budget question are all unaffected. The table in §9 and the receipt now carry the
exact value (`ledger_s_per_token`), and the linear figure is retained beside it as
`linear_s_per_token` so the approximation is visible rather than deleted.

Verifier `check_policy_ledger_price.py`: **PASS 43/43 checks, 5/5 negative controls** (a 64 B
anchor perturbation, a 1 KiB π inflation, a 1 B pin-saving inflation, a pin occupancy over cap,
and asserting pin invariance each fail their intended check). Receipt
`PEBBLE25_POLICY_LEDGER_PRICE.json`, `PEBBLE25_CHOSEN_POLICY_192.json` regenerated
deterministically (KL identical, prior receipt 4/4) with both fields.

Method note, second time in one day: the first draft of the correction script searched for
`PEBBLE25_MIXED_ALLOC.json` in the wrong directory and the verifier for it labelled all four
anchor rows `uniform`, which made one negative control un-targetable. Both were caught by the
runs, not by reading. The pattern is worth naming: a number that reproduces is not the same as a
number computed the way the ledger computes.

## Not claimed

* that these eight prompts generalise beyond themselves — the cluster interval is the honest
  bound and it is wide with 4 clusters
* that KL is the accepted criterion (decided 2026-11-24: margin gate = pass/fail, KL = objective)
* global optimality of any allocation, or that λ=0.03 or λ=0.01 is the best point on the frontier
* any measured hardware timing or throughput. §9/§10 do carry a PI **price**: π_B from the
  inherited roofline ledger at the inherited 19,468 MB/s prior, which is arithmetic over a
  prior, not a measurement and not a tok/s prediction — no RSP/CPU compute cost, no DMA
  overlap, no measured 25M PI rate
* that the **full-panel** KL of a *searched* policy is an unbiased estimate — half of §9's
  positions were visible to the search, so §9 is a comparability figure and the held-out
  verdict remains §7's report-half row
