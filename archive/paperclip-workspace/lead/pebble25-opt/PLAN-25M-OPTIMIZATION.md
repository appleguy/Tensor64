# Pebble-25M optimization: plan and first progress

Owner order (2026-11-21): pause Falcon, Tensor64 Lead owns Tensor64 work, focus on optimizing the
25M Pebble model. This is the plan plus what is already done, not a proposal.

Every number below is either quoted from a tool run in this directory or from the Web lane's
receipts. Nothing is estimated in prose.

---

## 0. Policy of record (decided 2026-11-24, owner-delegated to lead)

**Adopted: KL allocation λ = 0.01.** Fallback if a byte constraint appears: λ = 0.03.

| | adopted λ=0.01 | fallback λ=0.03 | uniform W5 (reference) |
|---|---:|---:|---:|
| payload | 18,361,720 B | 16,880,520 B | 16,619,400 B |
| Δbytes vs W5 | +10.484 % | +1.571 % | — |
| π_B/token | 14,820,336 | 13,338,624 | 13,080,752 |
| s/token (ledger) | 0.761267 | 0.685157 | 0.671911 |
| tok/s (ledger) | 1.313599 | 1.459519 | 1.488 |
| KL, **held-out report half** | **0.015859 (−62.99 %)** | 0.034544 (−19.39 %) | 0.042854 |
| KL, full 192 (comparability only) | 0.017615 (−67.09 %) | 0.040574 (−24.20 %) | 0.053529 |
| argmax /192 | **175** | 170 | 171 |
| gate at τ*=0.54917 | **PASS (both halves)** | fail on full panel (1.2241) | PASS (defines τ*) |

The decision is recorded in `PEBBLE25_POLICY_DECISION.json` (message `gc-wisp-o112gs`): no hard
16.6 MB ceiling, λ=0.01 is the best-KL gate-safe point and stays above 1 tok/s. It agrees with
`PEBBLE25_GATE.json`'s own `best_qualifier`; four policies qualify at τ* on the held-out half and
λ=0.01 has the lowest KL of the four. The `role` labels inside `PEBBLE25_CHOSEN_POLICY_192.json`
("chosen"/"alternate") are this seat's pre-decision labels and are superseded — the receipt's
**measurement** fields are untouched and remain authoritative.

Byte floor: no structural mechanism in hand goes below 16.6 MB. Step 7 and 7b both closed as
measured negatives (see `RESULT-LOWRANK-PRESCREEN.md`).

---

## 1. Falcon is paused, not damaged

| item | state |
|---|---|
| `b-5fbif` umbrella (P1, owner-order) | deferred, resume trigger "owner lifts 25M priority" |
| `b-5fbif.26` (W8 head, SD stalls) | deferred, same trigger |
| retained baseline | pump3, mean 9.020 / median 9.021 s/token, parity 32/32 IDs+CRCs, `878baa18d` |
| rejected, reverted, do not retry | sched1 early-K (9.298/9.142, revert `2686d1360`), slab2 (10.288/10.052, revert `8180aeefd`) |
| paused next slice | instrument slab-ready vs consumer-start in head-0 mamba; not sent |
| live processes at pause | none; no pending Web send; SC64 free |
| resume record | `workspaces/tensor64/lead/FALCON_PAUSE_CHECKPOINT-20261121.md` |

Resume = read that file, confirm pump3 still builds, restart from the paused instrumentation slice.

## 2. What was not disturbed

- `sabi8-bridge` (pid 4303) untouched; no GPU lease requested.
- `web-runs/t64-pebble25-quality-20261121` is read-only to me. The Web lane owns 25M quality
  measurement; I do not overwrite its receipts.
- No SC64/console/ROM run, no canonical Tensor64 repo edit, no new worktree, no Paperclip write.

## 3. A correction to carry forward

`RESULT.md` prints 0.769 / 1.031 / 1.550 tok/s next to the three PI floors. Those are the floor
model's own "ceiling if all other costs were zero", not measurements — the same three numbers come
out of `pebble25_128_roofline.py` by arithmetic. **There is no physical 25M PI measurement anywhere
in this program.** My first pass compared them as if they were measurements and read a 0.04% match
as calibration; that inference was circular and is withdrawn. The floors are analytic.

## 4. What 25M actually spends its token on

The model reads its entire weight stream every token, over an inherited prior of
19,467,979 B/s. So per-token time is a byte count, and the ledger below is the whole problem.

W6 code ledger (bytes, share of the 18,993,600 B code total), from `PEBBLE25_PI_FRONTIER.json`:

| component | bytes | share |
|---|---:|---:|
| mamba2 `in_proj` (6 layers, 2707x608) | 7,796,160 | **41.0%** |
| mamba2 `out_proj` (6 layers, 608x1216) | 3,326,976 | **17.5%** |
| mlp `fc1` | 2,334,720 | 12.3% |
| mlp `fc2` | 2,217,984 | 11.7% |
| attention `wqkv` | 1,751,040 | 9.2% |
| embedding+head `wte` (tied, full matrix per token) | 983,040 | 5.2% |
| attention `wo` | 583,680 | 3.1% |

Resident side, which is what limits pinning:

| resident term | bytes | note |
|---|---:|---|
| SMM state FP32, 6 layers | 3,735,552 | not PI-charged, pure RDRAM cost |
| runtime scratch + stage + libdragon + stack + safety priors | 1,980,480 | 1.4 MB scratch is borrowed from 10M, unlinked for 25M |
| KV at 128, FP16, 2 layers | 622,592 | PI-charged |
| conv ring FP32 4-tap | 141,312 | PI-charged |
| nonmat F32 controls | 233,944 | |
| group64 F16 scales (W6) | 791,400 | |
| **fixed total** | **7,505,280** | leaves **883,328** to pin weights |

Two facts fix the shape of the whole problem:

- **1 MB of RDRAM freed is worth 51.37 ms/token** (`3.735e-2` s/MiB), because a freed byte can pin
  a weight byte that would otherwise stream.
- The tied head forces the full `wte` read per token, so there is no free lunch there. I checked
  that first because it looked like one; it is not.

## 5. The frontier (analytic, single-assumption deltas)

Reproduced the Web lane's three floors bit-exactly first, then varied one resident dtype at a time.
Full grid: `PEBBLE25_PI_FRONTIER.json`.

| format | resident dtypes | pin cap | seconds/token | delta vs W6 base |
|---|---|---:|---:|---:|
| W6 | SSM F32, KV F16, conv F32 | 883,328 | 0.969924 | baseline |
| W6 | SSM **F16**, KV F16, conv F32 | 2,751,104 | 0.874457 | **-9.84%** |
| W6 | SSM F16, KV **INT8**, conv F32 | 3,062,400 | 0.842218 | -13.17% |
| W6 | SSM F16, KV INT8, conv **F16** | 3,133,056 | 0.834565 | **-13.96%** |
| W5 | SSM F32, KV F16, conv F32 | 883,328 | 0.810208 | -16.47% |
| W5 | SSM F16, KV INT8, conv F16 | 3,133,056 | 0.671911 | -30.73% |
| W8 | SSM F16, KV INT8, conv F16 | 3,133,056 | 1.160595 | +19.66% |
| W4 | SSM F16, KV INT8, conv F16 | 3,133,056 | 0.509426 | -47.48% |
| anything | all weights pinned (needs 12.7-25.3 MB resident) | n/a | 0.039 | unreachable |

**W5 at group64 is priced now** (40 B/group, byte-aligned: 64 codes x 5 bits = 320 bits). It is a
recorded-format row I added to `PEBBLE25_PI_FRONTIER.json` as `bit_width_streams` with
`recorded: false`, so it is not confused with the Web lane's three asserted floors.

| bit width | B/group | codes-only stream | codes-only tok/s | compute headroom at exactly 1 tok/s |
|---|---:|---:|---:|---:|
| W4 | 32 | 12,662,400 B | 1.5375 | 34.96% |
| **W5** | **40** | **15,828,000 B** | **1.2300** | **18.70%** |
| W6 | 48 | 18,993,600 B | 1.0250 | 2.44% |
| W8 | 64 | 25,324,800 B | 0.7687 | -30.08% |

W5 is the only width in the neighbourhood that leaves a realistic decode budget at 1 tok/s. One
caveat to carry: at W5 the optimal pin is **`wte` alone** (819,200 B) because `wte` now fits the
883,328 B cap, whereas at W6 the cap excludes `wte` and the knapsack picks a 875,520 B mix. So the
W5 and W6 rows pin *different matrices*; that is the knapsack's answer, not an inconsistency.


So: **resident slimming is worth about 14% and no more**, and the whole of it is a numerical
change that nobody has measured for 25M. The bit-width step is worth 33% (W6→W4) but costs
18.6x the KL (8.883e-3 → 1.649e-1).

### W5 is measured now (2026-11-24, `w5-format-probe/RESULT.md`)

The W5 row was priced but not recorded. Same GPTQ group64 quantizer, same calibration and
evaluation prompts, same evaluation metric as the anchors above (anchors reproduced to 1e-4
relative, identity KL 0.0):

| width | payload MB | eval KL | eval argmax | vs W6 |
|---|---:|---:|---:|---:|
| W8 | 26.116 | 5.8812e-4 | 0.9792 | -15.1x |
| W6 | 19.785 | 8.8831e-3 | 0.9167 | 1x |
| **W5** | **16.619** | **3.8899e-2** | **0.9167** | **+4.38x** |
| W4 | 13.454 | 1.649e-1 | 0.8125 | +18.6x |

W5's packed size is 15,828,000 B of codes + 791,400 B of FP16 scales = 16,619,400 B,
matching this plan's codes-only figure and the pack/unpack witness at 40 B/group. The curve
is geometric at ~4.2-4.4x KL per bit removed. W5 is the only width that leaves realistic
decode headroom (0.671911 s at all-F16 state, 18.70% at 1 tok/s), but 3.89e-2 is still far
above the frozen 1e-6 surrogate, so this sharpens step 6 rather than answering it.

### What the widths do to tokens, not to KL (2026-11-24, `w5-format-probe/RESULT-GENERATION.md`)

KL is not something the owner can price, so the same four widths were scored on the
sampler's own output: 8 prompts, prefix-matched on FP32's trajectory (192 aligned
positions) plus free-running greedy trajectories. Anchors reproduced exactly on the
anchor-prompt subset, so it is the same measurement extended.

| width | KL (192 pos) | top-1 match | exact 24-token sequences | median first divergence | worst rank of FP32's token at the divergence |
|---|---:|---:|---:|---:|---:|
| W8 | 6.87e-4 | 190/192 | 6/8 | none | 2 |
| W6 | 1.0867e-2 | 181/192 | 1/8 | 7.5 | 3 |
| **W5** | **5.3529e-2** | **171/192** | **0/8** | **4.0** | **4** |
| W4 | 2.2102e-1 | 149/192 | 0/8 | 2.0 | 14 |

Two things this settles that KL could not:

* **W5 does not lose FP32's token.** At every first divergence it still ranks FP32's
  choice 2nd-4th of 2048, and 6 of 8 happen where FP32's top-1 margin was under 0.25
  logits. W5 reorders coin flips. **W4 does lose it** — one case ranks FP32's own token
  14th and 5 of 8 divergences occur at comfortable margins, so W4 damages confident
  choices. That, not the KL ratio, is the W5/W4 break.
* **Greedy trajectories are not reproducible at any width below W8**: W5 agrees on 89.1%
  of individual next-token choices yet never reproduces a 24-token sequence. That is a
  constraint on cache-resume and cross-build gates, not evidence of worse text.

Decision relevance: if the criterion is "same token", W5 sits at 0.891 against W6's 0.943
while removing 3.17 MB of PI stream. If the criterion is distributional distance, W5 is
4.93x W6 and the answer flips. Step 6 is now a choice between two measured criteria
instead of a choice between two unmeasured ones.

### Uniform width is not the frontier, and the criterion picks the policy (2026-11-24, `w5-format-probe/RESULT-MIXED-ALLOC.md`)

The cleared question at this point was "which width", and that was the wrong question. A
per-matrix bit allocator (21 matrices × {4,5,6,8}, coordinate descent on KL + λ·MB) searched on
prompts 0/2/4/6 and reported on 1/3/5/7 — 96 held-out positions, split fixed before the search.
Three of four λ sit **13-36 % below the chord** between the straddling uniform widths, so uniform
widths no longer dominate. But nothing mixed beats uniform W5 on KL at W5's bytes or fewer: the
cheapest improvement is **+1.57 % bytes for −19.39 % mean KL** (paired cluster CI excludes zero,
69/96 positions better). And that same policy is **3 argmaxes worse** than W5.

That is the sharpest instance of the width-criterion divergence so far, because it is one policy
at one budget being ranked on opposite sides by two metrics. Step 6 now has a price on both
sides rather than two unmeasured options:

* **KL criterion** → the search space is allocations, not widths; W5 + 1.6 % bytes buys 19 % of
  the KL budget, and the uniform table is not the frontier.
* **top-1/token criterion** → **no allocation lever at all.** The same search run against
  `misses + λ·MB` (5e) could not reach W5's 89/96 at or below W5's bytes; the cheapest point
  matching W5's count costs +6.08 % bytes and is therefore byte-dominated by uniform W5. So the
  uniform ladder 89 → 91 → 95 of 96 stands and W6 is the honest step at +19.0 % bytes.

The asymmetry between those two bullets is the finding: in the same space, with comparable
evaluation counts, the KL objective found 13-36 % improvements and the top-1 objective found
nothing. Argmax is a nearly flat function of distributional distance on this model — the point at
W5's count still has 22.5 % lower KL than W5 — which is the same weakness `b-tx1ci` branch B
measured from the corruption side (argmax needed 30-100 % of state RMS before a single flip,
while a logit compare caught 0.1 %). It is a poor objective, and now that is measured twice.

Structural by-product for step 7: `blocks.3.wo` goes to 4 bits at the first λ and never returns
(cheapest matrix per byte), `blocks.3.wqkv` and `wte` hold 6 bits longest (most expensive), and
the middle assignments *wobble between λ values*, which says per-matrix width is close to
exhausted past this point. Step 7's structural reduction composes with allocation; this prices
the allocation half so step 7 does not start blind.

Limits that must travel with these numbers: the report half is easier than the published
192-position panel (report/full KL ratios 0.678-0.896), so mixed KLs are comparable only within
that table; coordinate descent is a local search, not an optimality claim; 4 prompt clusters make
the interval coarse. The first (unsplit) allocator run is withdrawn.

### The measured result: resident narrowing is numerically free

`PEBBLE25_STATE_PRECISION.json`, host CPU, device-faithful token-by-token decode with a carried
cache, same pinned checkpoint, same 48-position metric as the weight table. Identity control
reproduced the FP32 reference bit-exactly.

| narrowed state | mean KL (bits) | max KL | argmax |
|---|---:|---:|---:|
| SSM F16 | 2.261e-7 | 1.21e-6 | 1.0000 |
| conv F16 | 5.755e-8 | 3.04e-7 | 1.0000 |
| KV F16 | 6.855e-8 | 4.28e-7 | 1.0000 |
| all three F16 | **3.477e-7** | 1.62e-6 | **1.0000** |
| SSM BF16 | 1.568e-5 | 9.85e-5 | 0.9787 |
| FP32 full-span vs FP32 incremental (instrument noise floor) | 1.377e-11 | 1.33e-10 | 1.0000 |

So the full -13.96% frontier is admissible: the all-narrowed state costs 3.48e-7 mean KL against
W8 GPTQ weights at 5.88e-4, three orders of magnitude below the weight error already accepted, at
unchanged argmax. **BF16 state is not free** (1.57e-5, argmax 0.9787) — use F16, not BF16.

## 6. Where the real asymmetry is

58.5% of the code stream is `in_proj` + `out_proj` in the six Mamba2 layers. No format or state
choice touches that; only a change to what those matrices *are* does (low-rank / structured
residual / QAT). That is the Web lane's track, and it is the only path to a >2x win. My track
supplies the price of everything else and the acceptance accounting, so that track is not
optimizing against a wrong budget.

## 7. The gate problem blocks acceptance, not speed

Every quantized policy fails the frozen 1e-6-bit surrogate, including the best one (W8 GPTQ
5.8812e-4, 588x over). The 1e-6 criterion was built for the 10M model and is unattainable at 25M
by any format we can express, so "optimize until the gate passes" is not a reachable goal and
cannot be the plan's success condition. A real acceptance criterion (downstream task panel) does
not exist yet: T-34 G1(b) has no authorized evaluator, G2-B is UNCLEAN, and 48 positions with
overlapping top-1 intervals is not a panel.

**This is the one decision I need from the owner**, because it changes what "optimized" means:
speed at accepted fidelity, fidelity at accepted speed, or a hardware-validated bring-up.

## 8. Sequence

| # | step | owner | state |
|---|---|---|---|
| 1 | Falcon pause + resume record + beads deferred | lead | **done** |
| 2 | PI frontier over resident dtypes and bit widths, floors reproduced bit-exactly | lead | **done**, `PEBBLE25_PI_FRONTIER.json` |
| 3 | Retract the circular tok/s calibration claim | lead | **done**, section 3 |
| 4 | Measure whether FP16 resident state costs fidelity (device-faithful token-by-token decode) | lead | **done**, `PEBBLE25_STATE_PRECISION.json` |
| 5 | Price W5 group64 (the unmeasured point of the format curve) | lead | **done**, section 5 |
| 5b | Measure W5 group64 fidelity at 25M (fill the `recorded: false` row) | lead | **done**, `w5-format-probe/RESULT.md`, 36.0 s host CPU |
| 5c | Measure what each width does to sampled tokens, so a criterion can be priced | lead | **done**, `w5-format-probe/RESULT-GENERATION.md`, 180.6 s host CPU |
| 5d | Test whether uniform width is even the right search space (per-matrix allocation, 4/4 split) | lead | **done**, `w5-format-probe/RESULT-MIXED-ALLOC.md`, 641.6 s search + 111.2 s re-measure |
| 5e | Run the same allocation search against top-1 instead of KL, to test whether a top-1 criterion has any allocation lever | lead | **done**, same RESULT §6, `PEBBLE25_ALLOC_TOP1.json`, 467.7 s. Answer: **no** policy at or below W5's bytes reaches W5's raw argmax count. **Scope note (2026-11-24): raw argmax is not the owner's criterion** — the chosen gate is margin-gated, so this row prices the wrong proxy and must not be read as "a top-1 gate has no lever" |
| 5f | Re-evaluate every policy against the owner's actual gate (margin-gated confident-choice) and pick the qualifying policy with the lowest KL | lead | **done**, `PEBBLE25_GATE.json`, 73.7 s, verifier 171/171 + 4 gate negative controls. Threshold derived, not assumed: a policy passes at τ iff τ exceeds the max FP32 margin among its top-1 flips, so "W5 passes, W4 fails" fixes τ* = nextafter(W5 worst flip, +inf) = **0.54917**. **KL λ=0.03 PASSES** (worst flip 0.5492 = W5's own, so it passes across the whole Round-1 interval): +1.571 % bytes, **−19.39 % KL**, 0.685157 s/token (exact ledger price, §5i). No gate-passing policy at or below W5's bytes improves KL. Caveat: on the full 192 panel W5/W4 share one worst flip margin (1.58608) so the gate does not separate them — it is a filter at a stated τ, not a width ranking |
| 5g | Put the chosen mixed policy on the published 192-position panel, so its KL is quotable beside W5's 5.3529e-2 instead of only the half-panel ratio | lead | **done**, `PEBBLE25_CHOSEN_POLICY_192.json`, 68.0 s. λ=0.03 is **−24.20 % KL** on 192 positions (held-out −19.39 % stays the honest estimate) at +1.571 % bytes, 0.685157 s/token; λ=0.01 is −67.09 % and 175/192 argmax at +10.484 % bytes, 0.761267 s/token. **τ\*=0.54917 does not certify W5 on the full panel either** (its worst flip is the 1.5861 position shared with W4), so the gate separates by margin order, not by pass/fail: λ=0.03 margin 1.2241 < W5's 1.5861, λ=0.01 = W5's own 0.5492 and passes on both halves |
| 5h | Price every remaining W6@128 state-precision combination on the ledger (b-zy1be, n64-console) | n64-console | **done and accepted 2026-11-24**: 48 points, headline SSM F16 / KV INT8+F16 scales / conv F16 / controls F16 = 16,162,208 pi_B, 0.830194 s, −14.41 %; grid min −14.49 %. 47/48 points `fidelity: unmeasured`, all 16 KV-INT8 points unmeasured, the one measured point cited by reference. My independent check PASS 9/9 + 3/3 controls, 48-row arithmetic verified. Two items for later: KV head padding turns −3.60 % into −1.11 % (kernel question, Web), and the +−10 % prior band is 0.7547–0.9224 s. **Price rule learned here (carry it): a step costs its bytes plus the pin flip it triggers** — the F16 KV-scale term is +0.842 ms at controls-F16 but +2.651 ms at controls-F32, because 16,384 B crosses a knapsack threshold and the pin set changes (3,128,736 → 3,093,504 B) |
| 5i | Re-price every reported policy with the ledger's own π formula, after n64-console's pin-flip correction | lead | **done 2026-11-24**: my s/token column was `W5 + Δpayload/BW`, which assumes Δπ = Δpayload. It does not — a per-matrix allocation moves `scales_B` (hence the pin cap), moves `embed_row` (wte is one of the 21), and **flips the pin set on 4/4 mixed policies** (λ=0.03 pins 6 matrices where W5 pins 5, `wte` enters). Re-priced with `optimal_code_pin` after reproducing all four uniform all-slimmed rows exactly: λ=0.03 **0.685157**, λ=0.01 **0.761267**, W5 0.671911, W6 0.834565, W8 1.160595, W4 0.509426. Error of the linear form ≤0.87 ms (W8), +0.17/+0.14 ms on the two recommended points (it *overstated* them by 0.02 %). No KL, argmax or gate number changes; ordering and the >1 tok/s margin unaffected. `PEBBLE25_POLICY_LEDGER_PRICE.json`, verifier PASS 43/43 + 5/5 controls |
| 5j | Record the lead's byte-budget decision and restate the policy of record | lead | **done 2026-11-24**, `PEBBLE25_POLICY_DECISION.json`. Lead (alias claude-rc, owner-delegated) adopted **λ=0.01** on message `gc-wisp-o112gs`: no hard 16.6 MB ceiling, best-KL gate-safe point, stays above 1 tok/s; λ=0.03 retained as the fallback if a byte constraint appears. λ=0.01: 18,361,720 B (+10.484 % vs W5), π_B 14,820,336, **0.761267 s/token**, 175/192 argmax, full-panel KL −67.09 %, **held-out −62.99 %**, gate PASS on both halves. Falls out consistently: the gate receipt already ranked λ=0.01 `best_qualifier` |
| 6 | Price a real acceptance criterion with the owner, then re-anchor W5/W6/W8 against it | owner + lead | **decided 2026-11-24 ~16:25Z**: gate = margin-gated confident-choice (pass/fail), KL = allocation objective. 5d's +1.57 %/−19.39 % candidate now qualifies or not on 5f, not on argmax count |
| 7 | Structural reduction of `in_proj`/`out_proj` bytes (QAT or low-rank residual) | lead | **CLOSED 2026-11-24: negative survives at a corrected magnitude — 1.776× W6, not 3.8×**, b-q9020. Corrected by tensor64-max's measured audit (`gc-wisp-jy18yh`; receipts `web-runs/t64-b-q9020-lowrank-20261124/`, SHA256SUMS 5/5 OK, I re-checked the JSON). Two premises in the first closure were **false**: (a) the quantizer **does** offer 5 bits — `w5-format-probe/pebble25_mixed_alloc_probe.py` has `WIDTHS=(4,5,6,8)` and the uniform-W5 anchor is a measured point — so equal bytes forces the residual 6→5, not 6→4, and the KL-scale argument built on `single_4bit` is mispriced; (b) the rank-64 cap holds only at 8-bit factors — at 4-bit factors the exact cap is **rank 95 in / 79 out**. Corrected equal-byte frontier on the real 192-position harness (anchors reproduce exactly: W6 1.086751e-2/181, W5 5.352885e-2/171, FP32 identity 0.0, r=0 bit-identical to W6): best feasible point **r95/79, 5-bit residual + 4-bit factors, 19,783,668 B (99.993 % of W6) → full-192 KL 1.93011e-2 = 1.776× W6**, 175/192; held-out report-96 1.55366e-2 = 1.596×, 88/96, worst flip margin 0.4664 < τ* 0.54917 (passes the gate). Recovers 80.2 % / 82.5 % of the W5→W6 KL gap; 100 % needed. Others: r64 5/6 2.31×, r64 5/4 2.19×, r64 4/8 6.73×, r128 4/4 5.00×. **Decisive argument, independent of the magnitude: every equal-byte point is dominated by the adopted λ=0.01 policy (18,361,720 B, 1.7615e-2), smaller and better.** Sign unchanged — no rank retune; what could change it is a format change (residual width finer than {4,5,6,8}, or 5-bit/shared factor storage under a KL-priced test). The original prescreen receipts stay as evidence and are marked superseded |
| 7b | Shared input-side low-rank basis across the six `in_proj`, to amortise basis bytes 6× and break the rank cap | lead | **DONE 2026-11-24, second negative**, `PEBBLE25_SHARED_BASIS_SCREEN.json`. Sharing does break the cap — affordable rank 64 → **128** — but captures only **30.15 %** of group energy, and that is the *optimal* shared subspace (top eigenvectors of `Σᵢ Wᵢᵀ Wᵢ`), so it is an upper bound, not an estimate. 70 % of the energy stays in the 4-bit residual; rank 384 at +50 % bytes reaches only 0.734. Root cause: the six top-64 subspaces are at the random baseline (median mean-cos² **0.1236** vs 0.1053 expected for 64 of 608 dims), so there is no shared structure to amortise. **The low-rank family is closed for these matrices**. Premise note added 2026-11-24: the "rank 64" cap is specific to 8-bit factors (4-bit factors allow rank 95/79), but this screen's affordable-rank number came from its own byte calculation and its result is an *upper bound on the optimal shared subspace*, so the factor-width correction cannot revive it |
| 8 | Fidelity-free tile-layout decoder for **all three adopted widths** (4/5/6-bit = low-nibble tile + K∈{0,1,2} high-bit plane), bit-exact and under **1.754** instr/code | Web lane | prompt staged and **revised 2026-11-24** (`turn08-prompt.txt`; the pre-revision copy is kept as `turn08-prompt.BEFORE-5bit-revision.txt`). Two corrections, both forced by the adopted λ=0.01 pack: (a) **a 6-bit-only decoder cannot run it** — 5-bit is the second-largest bucket, 7 matrices, 6,630,000 B = **37.7 %** of code bytes, covering the six 2707×608 `in_proj`; the deliverable is now K∈{0,1,2} planes at 256/320/384 B per 8×64 tile (32/40/48 B per 64 codes + 2 B scale); (b) the budget is **tighter than 2.269**, because the adopted pin set (5 matrices, 3,132,416 B) shortens the PI wall (π_B 14,820,336 → 47,579,207 cycles) while the 25,324,800-code MAC is unchanged → **44,413,607 cycles = 1.754 instr/code** (λ=0.03 would be 1.566). Byte identity re-verified: 17,570,320 code + 791,400 scales = **18,361,720 B**, exactly the ledger. **DISPATCHED 2026-11-24T18:55Z, QUEUED for the pump** — ticket `2a891b` (position 1, reason "3 unresolved turns, cap 3"), marker `web-runs/t64-pebble25-turn08-20261124/turn08.marker`, prompt sha `f9dfb98392df…`, continued thread `6b022495` in project `g-p-6aea…-tensor64web`. Two earlier attempts died on a raw SMB `EAGAIN` from the admission flock and left no marker; the queued attempt is the only provider-facing one. Effort is **Extra High, not Pro**: `--pro-override` does not lift the follow-up rule, which needs `ZAGENT_WEB_PRO_FOLLOWUP=1` and the deployed wrapper does not forward it. Extra High matches turns 1–3 of the thread. Dispatch record: `web-runs/t64-pebble25-turn08-20261124/RESULT.md`. |
| 9 | Physical PI **confirmation at pack scale**: does the 2.4078 ticks/B reference hold for a sustained 18,361,720 B stream, and does PI stay additive under concurrent CPU/SP load? | n64-console | **LEASE GRANTED** by lead, 2026-11-24 (`gc-wisp-o112gs`); bead **`b-lorme`**; run sheet `STEP9_RUN_SHEET.md` written before starting, as the lease requires. **Premise corrected in the sheet**: 2.4078 COUNT ticks/B is *already* a physical reference (`2026-11-17_n64_numerics_design_study.md:50`, from `cpu_data_path_probe` at 512 KiB), so this is **confirmation at scale, not a first measurement** — what is analytic in the ledger is the byte count, not the rate. Prediction fixed before the run: 0.9432 s at 19.468 MB/s; 0.9563–0.9979 s in the loaded range. Decision rule fixed before the run: **< 18.4 MB/s restates every π-based s/token figure**; ≥ 18.4 MB/s retires step 9 as confirmed with no number changing. |
| 10 | **5-bit pack path for the adopted λ=0.01 policy** — the pack is 37.7 % 5-bit code bytes and the packer had no 5-bit mode | lead | **done 2026-12-01**, Studio-local host CPU only. `scripts/build_pebble_pack.py` now quantizes/packs 5-bit (8 codes → 5 bytes, LSB-first, byte-identical to the W5 probe's `pack_signed_group64`), has a per-tensor roundtrip check, `--bits 5` and `--policy`; the guest `pb_code_at()` and `pb_matvec()` decode 5-bit (32-bit-only bulk path); `scripts/pebble_pack_ref.py` dequantizes 5-bit; `scripts/pebble_policy_pack.py` builds a policy-shaped pack from an existing pack. Policy-shaped pack from the local W6 pack is **18,361,720 B = 17,570,320 code + 791,400 scales**, widths 4-bit 194,560 / 5-bit 6,630,000 / 6-bit 10,745,760, SHA `1ddf4211…`; C vs NumPy parity exact at 4/5/6 bits; host demo runs it (median 12.337 ms/token vs 11.430 for W6). The real FP32-checkpoint pack still needs the Mac Pro checkpoint; the ROM rebuild needs the absent N64 toolchain. Report: `docs/research_notes/2026-12-01_pebble25_5bit_pack_and_perf.md`. |
| 11 | **RSP tile+plane re-packer** (turn-08 deliverable #5): canonical row-major pack → 256 B low-nibble tile + K-bit high plane per 8×64 tile, same lane=row mapping | lead | **done 2026-12-01**, Studio-local host CPU only. `scripts/pebble_tile_repack.py` writes a `T64TIL01` container (same 80 B header / 84 B entries, `flags` bit 0 = 1); per-row-per-group bytes 34/42/50 for 4/5/6-bit, so the policy pack's tile total is **exactly 18,361,720 B**, identical to the canonical payload. Codes and scales round-trip exactly for all 21 quantized tensors, including the partial 8-row block of the 2707-row `in_proj` (3 rows). Tile pack SHA `e22aac6d…`, file 18,601,552 B. The C reference decoder (`pebble_tile.c`) is **bit-exact** against the canonical row decoder over all 24,428,224 quantized values (`host_tilecheck`, 0 mismatches). The RSP kernel that consumes this layout is written in step 13; the layout was then revised to `T64TIL02` (rows stored one after another inside each 8-row block) so a row loop needs two `lqv`, one or two `llv` and one `lh` instead of 16 strided loads. Byte counts per row and the 18,361,720 B total are unchanged; tile pack SHA is now `1806bb46…`, `host_tilecheck` still 0 mismatches. |
| 12 | **KV INT8 fidelity at the adopted state point** — the 0.761267 s/token policy assumes KV INT8, but the core stored KV as fp32 and the fidelity was unmeasured | lead | **first measurement 2026-12-01**, Studio-local host CPU only. `PB_KV_INT8=1` adds a per-head-per-position symmetric int8 cache (scale = amax/127, factored out of the dot product); default path unchanged. Same 32-token sequence, fp32-KV vs int8-KV logits: **mean KL 0.000229 bits, max 0.002496, argmax 31/32**, max abs logit diff 0.190; the one flip is a 0.022 near-tie. Byte cost 311,296 B codes + 8,192 B fp16 scales = 319,488 B, +8,192 B over the ledger's KV line → π_B 14,828,528 (+0.055 %), s/token 0.761688. Not the 192-position quality set and not the FP32-checkpoint pack; a first measurement, not a gate result. |
| 13 | **RSP GEMV kernel for the tile+plane layout** — instruction stream and count against the 44,413,607-cycle / 1.754 instr-per-code budget | lead | **done 2026-12-01**, Studio-local, SIM-PIPE-UNVALIDATED. `benchmarks/n64/rsp/pebble_tile_gemv.S` has one row loop per width (4/5/6-bit) over the `T64TIL02` layout: two `lqv` + one/two `llv` + one `lh` per 64-code row, low/high unpack, 16 `vmadm`, `vsar ACC_MD`, scalar lane sum, bias subtract, inline FP16→Q15 scale, Q10 output. `scripts/predict_pebble_rsp_gemv.py` scales the loops by the policy pack's exact width histogram through `codesign/event_sim/rsp_pipe.py`: **39,936,068 cycles vs 47,579,207** (16.06 % headroom), **1.3758 instr/code vs 1.754**; per width 4b 1.2012 cyc/code, 5b 1.5918, 6b 1.5762. At 62.5 MHz that is 0.639 s/token of RSP issue, leaving 0.122 s/token of the 0.761 s budget for DMA/RSPQ/prologue. Fixed-point contract: per-lane bound 32,640 < 32,768 so `ACC_MD` alone is exact; 84 random rows worst Q10 error 0.992 LSB vs float; worst measured lane partial 1,024. Report: `docs/research_notes/2026-12-01_pebble25_rsp_tile_gemv.md`. |

Step 9 is the only way any of these seconds stop being analytic. It is one bounded read-only
measurement, and it retires the prior the entire 25M argument rests on.

## 9. Stop conditions

- Stop optimizing speed if step 4 shows resident narrowing costs more fidelity than the 14% is
  worth at whatever criterion step 6 settles.
- Do not chase mixed precision again: the owner's own 25M data has it 1.17x worse than uniform
  interpolation at equal bytes.
- No hardware run, no ROM, no console work until a lease is explicitly granted.
