# Tensor64 senior adjudication (SCO-335)

**Seat and provenance.** Claude Opus 5.5 (`claude-opus-5-5` per this session's system configuration) in the owner's Claude Code CLI on Scotts-Mac-Pro.local, session `session_01QMN4wcQxfzkvShyfcEBYEx`, 2026-10-31 (Pacific). No runtime metadata tool independently attests model or effort for this seat. **Conflict disclosure:** I am the same model family as the Opus 5.5 Stage A reviewer, so my ranking of that report carries self-preference risk. I scored it against the same source checks as the others and list its errors. Assignment SHA-256 `356a0b75…bb40` verified. Packet `4b0af354…96d6` verified (38,369 B). All six review bodies hash-match the readiness inventory. Labels: PHYS (console), HOST, SIM, ANALYTIC (arithmetic under stated assumptions), ADVICE.

## Executive verdict

1. **The frozen packet omitted the program's decisive physical record, so all six reviewers solved an easier-looking but stale problem.** The repository decision ledger (`docs/research_notes/ULTRA_DECISION_LEDGER.md`) already records:
   - a *trained* 8K L110 model generating on the console at **433.4 ms/token (2.31 tok/s) in 6.89 MiB, with 160/160 tokens matching host** (L47, L59);
   - the CDB3 5×2×2 d512 geometry (the champion's shape) with real SD Engram at **835.50 ms/token (1.197 tok/s), strict verifier n=3, high-water 8,126,704 B** (L385);
   - an event simulator predicting held-out whole-token deltas within **0.22–0.25%** (L378–L385).

   Every reviewer's top "first physical full-token harness" recommendation was **already done** for synthetic weights.
2. **The binding constraint is model quality per byte and MAC, not hardware feasibility.** Two 16K champion students (CE and partial-KD, 200,015,872 positions each) finished on 2026-10-29 (SCO-165) and **have never been evaluated**. Their prepared evaluation (SCO-228) was never run.
3. **The "+20,976 B over strict" deficit that five reviewers ranked #1 is a soft tier, not a hard limit.** Strict 7,597,480 B is SOL5's measured high-water (L38). The owner approved a +10% stretch tier of 8,357,228 B on 2026-10-19 (L231). Fit is decided by a measured champion-shaped high-water against stretch.
4. **The real unowned blocker for 16K text on the console is the numerical ABI.** SCO-173 (Sol N1) is marked *done*, but its verdict is negative: strict parity fails and the deployment ABI is missing (Q15 scale 3276 vs 3277; no router tie rule). No slice owned the fix until SCO-340.

## Evidence the packet omitted (verified in source)

| Fact | Class | Source |
|---|---|---|
| Q6 "sample" = one 32×512 INT4 tile (8 commands × 64 columns, 16,384 MACs, 8 KiB codes); M=1 is 61.6 MMAC/s, dominated by small-command overhead | HOST/PHYS | `q6_candidate_contract.json`; `main_q6.c:236–246` |
| Production INT4 GEMV 120.66–129.4 MMAC/s; one-tile-per-command drivers 28–29 MMAC/s | PHYS | ledger L60, L178 |
| PI 14.72 MB/s at PWD5 (1 MiB); 19.46 MB/s at DOM1 LAT5/PWD4/PGS15, byte-exact over 128 MiB | PHYS | L178, L381 |
| CDB3 + real Engram: 950.99 ms at default PI; 835.50 ms at fast PI; Engram compute costs 0 wall ms on PI-bound shapes | PHYS | L352, L385 |
| MoE-8 expert streaming bit-exact, 93.37 ms/expert load, 748 ms (CPU-tail-bound; tail-on-RSP SIM 561.7) | PHYS/SIM | L357 |
| SD 512 B random read 793 µs, stalls during PI DMA | PHYS | L165 |
| Stretch tier +10% (8,357,228 B) owner-approved | POLICY | L231 |
| Trained L110 on console 433.4 ms/token, 6.89 MiB, tokens 160/160 | PHYS | L47, L59 |
| 8K CDB3-MoE-3B NLL 2.8607 vs CDB3-3B 2.8857 (MoE wins, one seed) | HOST-GPU | L393 |
| KD helps at 50M tokens, two seeds (−0.0474 mean) | HOST-GPU | L481 |
| 16K CE/KD students finished 1526 steps; val arrays byte-identical (not quality evidence) | HOST | SCO-165 |
| SCO-173 N1 verdict: parity FAILS, ABI MISSING | HOST | SCO-173 |
| Prospective holdout "upload permission denied" fixed (debugger launched before upload); 4-mode PHYS capture taken 18:04Z | PHYS | SCO-296 comments |

## Reviewer ranking by decision usefulness

The rubric covers six dimensions scored 0–3 each: evidence accuracy, fit, latency, quality/distillation, novelty and leverage, safety and implementation. The total is out of 18. All six Stage A reviews saw only the frozen packet, so none can be faulted for missing the ledger. I scored them on what they did with it.

| Rank | Reviewer | Ev | Fit | Lat | Q | Nov | Safe | Total | Most valuable | Material errors | Provenance caveat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Claude Opus 5.5 xhigh (Stage A) | 3 | 2 | 2 | 3 | 3 | 2 | 15 | CE quality floor decoupled from blocked teacher (D2); fit uncertainty is ~2.7 MB, so measure physically (D4); correct MAC count; bytes/s metric; token healing and non-canonical bias in targets | RSP 0.51–1.00 s/token used the small-command tile rate; production GEMV gives about 0.47 s, hidden under PI (L352). Its speculation break-even inherits that rate | Self-reported CCR metadata; same family as this adjudicator |
| 2 | GPT-6 Extra High (Stage A) | 3 | 2 | 2 | 3 | 2 | 3 | 15 | Most disciplined pass/fail gates; correct target contract; paired byte+memory reduction framing; noted the receipt/executable timer contradiction | No arithmetic errors found; least novel | Runtime model/effort unverified |
| 3 | Gemini 4 Argon High | 2 | 2 | 2 | 3 | 2 | 2 | 13 | Original MoE × speculation expert-union anti-synergy (E[k]=3.44 at M=4, verified); trie-subtracted target construction; top-64 + residual storage | Alt B "~3.5 MB resident core" is 6.8–10.2 MB of weights (t64calc test); Alt A/B PI and footprint numbers invented; SD latency guessed at 0.5–2 ms against measured 0.79–0.89 ms | AGY high; raw reply hashed |
| 4 | DeepSeek V4.1 Maya-S Max | 2 | 2 | 1 | 1 | 1 | 2 | 9 | Clear PI-bytes go/no-go framing; correct PI arithmetic | "20 tiles/token ≈5.3 ms": the token needs 3,452 tiles (172.6× undercount), which led to "RSP negligible"; misread first-byte cylinders as about 64 tokens/byte | Two segments stitched; first segment hit the cap on reasoning alone |
| 5 | GLM Maya-L low | 1 | 2 | 1 | 1 | 1 | 2 | 8 | Ordered host-first work sensibly | Treated Astra's superseded M≥2 NO-GO as standing | Low effort, local |
| 6 | GLM Maya-L xhigh | 1 | 1 | 1 | 0 | 1 | 2 | 6 | Spotted that Astra's 0.027% figure implies contention is not binding | Claimed 248,320 and "first-byte cylinder" were absent from the packet (both at L11); residual 7,288,424 B is wrong (7,218,584 B, and it placed the journal inside a total that excludes it) | xhigh configured, on-wire effort unconfirmed |

**Historical, scored separately (not Stage A).** Sol xhigh SCO-157 has the highest historical value. Its N1–N8 were dispatched and done as SCO-173–180, and its E9 line recorded the ~946–956 ms stand-in decoders that the packet trimmed. Astra SCO-155 is sound overlap methodology, but its Q6 NO-GO is superseded by the 09:04Z/09:06Z captures. SCO-71 has no new decisions. Earlier W4/W6 graded rounds (L291, L311) reached the same ordering (Opus first; GLM Flash close to Full at about a third of the time).

**Convergence warning.** Five reviewers agreeing that strict fit is the #1 blocker is not independent evidence. All five read the same trimmed packet framing. The physical record overturns that consensus.

## Claim-level matrix

| # | Claim (proposers) | Class | Status after source check | Falsifier / owner |
|---|---|---|---|---|
| 1 | +20,976 B strict deficit is the top blocker (Argon, GLM×2, GPT-6, DeepSeek) | ANALYTIC | Arithmetic verified; **framing superseded**: strict is a soft tier; stretch 8,357,228 B is owner-approved; CDB3 ROM measured 8,126,704 B | Champion-shaped ROM high-water: SCO-303 |
| 2 | Build the first physical full-token PI/SP harness (Argon D2, Opus D1, DeepSeek D1, GLM, GPT-6 #3) | PHYS proposal | **Already implemented** (L352–L385, n=3 strict, held-out sim) | n/a |
| 3 | RSP alone 0.51–1.00 s/token (Opus) | ANALYTIC | **Contradicted**: production rate gives 0.47 s for the gated champion; CDB3 measured PI-bound | SCO-303 ms/token |
| 4 | RSP negligible: 20 tiles ≈5.3 ms (DeepSeek) | ANALYTIC | **Wrong**: 3,452 tiles/token | t64calc regression test |
| 5 | PI rate contradiction, 5.27 vs 11.7–19.46 MB/s (Opus) | PHYS | **Resolved**: 64 KiB rung includes fixed overhead; 1 MiB = 14.72 MB/s; fast = 19.46 MB/s | n/a |
| 6 | Ship v1 at M=1, no journal (Opus D3, Argon D5, DeepSeek D5, GPT-6) | ANALYTIC/ADVICE | **Adopted for v1**: N4 rollback is incomplete and the MoE union inflates PI bytes. Opus's break-even is not the production cost: for dense PI-bound shapes, M=2 at 1.276 acceptance gives ≈1.56 tok/s (ANALYTIC). Untested post-v1 lever | Post-v1 dense replay |
| 7 | MoE × speculation expert-union anti-synergy (Argon) | ANALYTIC | **Original, verified** (E[k]=1.90/3.44/5.70 at M=2/4/8) | Trained-router replay |
| 8 | SD Engram latency is an unmodeled severe stall (Argon, Opus) | ANALYTIC | **Contradicted** by PHYS: 0 wall ms on PI-bound CDB3; SD placement worth 9.9 ms | n/a |
| 9 | N1 ABI not done (Opus, GLM, Argon) | HOST | **Partly wrong**: N1 done with a negative verdict; the fix was unowned | SCO-340 |
| 10 | CE-only quality floor first (Opus D2) | ADVICE | **Already trained (SCO-165), never evaluated**; this is the top quality action | SCO-339 |
| 11 | Valid 16K targets = marginalize teacher strings; cylinders overlap; EOS separate (Argon, Opus, GPT-6) | ANALYTIC | **Correct**. Existing SCO-301 projection keeps residual mass and separates EOS 248044 from 248046; top-32 retains 91.56% mean mass (HOST) | SCO-301/309 |
| 12 | Alt B resident shared-loop dense, about 7.25 MB at 1.5–2 tok/s (Argon) | ANALYTIC | **Numbers wrong**; also against owner capacity-first policy. The idea's small form is PHYS-proven (L110, 433 ms) | Fallback only |
| 13 | Keep the champion; let streaming absorb pressure (GLM-xhigh) | ADVICE | Plausible; pending SCO-339/303 | SCO-339 gate 2 |
| 14 | Report bytes/s alongside tokens/s (Opus) | ADVICE | **Adopted** in SCO-292 acceptance | SCO-292 |
| 15 | Matched dense/MoE challengers at equal service time (GPT-6, Opus, DeepSeek) | ADVICE | **Partly done at 8K** (A2 pair). At 16K: CE/KD exist; a dense 16K control is not yet trained | SCO-339 gate → SCO-302 |

## Independently verified arithmetic

Deterministic tools: `python3 -I` scratch script and Tensor64 `tools/t64calc` (commit `d22669a9`; `go test` pass).

| Quantity | Value | Note |
|---|---:|---|
| Physical − strict | 791,128 B | strict is a policy tier |
| Stretch − strict | 759,748 B | owner +10% |
| ctx128 streamed single-bank − strict | +20,976 B | stretch margin 738,772 B |
| ctx256 streamed single-bank − strict | +369,136 B | stretch margin 390,612 B |
| ctx256 resident/double − physical | +1,163,160 B | infeasible |
| 9,551,768 − 7,966,616 | 1,585,152 B | = second bank 495,360 + resident head 1,089,792 |
| ctx128 + 51,712 B journal | 7,670,168 B (+72,688 strict) | journal is outside the scenario |
| A2-implied non-core vs synthetic placeholders | 4,149,528 vs 1,380,864 B | Opus's ~2.7 MB discrepancy confirmed |
| PI time for 14,795,024 B | 1.264532 / 1.005097 / 1.002373 / 0.797790 / 0.760279 s | at 11.7 / 14.72 / 14.76 / 18.545 / 19.46 MB/s |
| Rate for 0.5 s (2 tok/s) | 29.590 MB/s | above every measured PI setting |
| Champion projection MACs | 56,557,568 /token (gated) | 3,452 tiles |
| RSP at 120.66 MMAC/s | 0.469 s | hidden under PI on CDB3 |
| CDB3 fast ROM − strict | +529,224 B | 230,524 B under stretch |
| L110 trained under strict | 372,791 B | PHYS |
| Teacher/student vocabulary | 15.16× | 248,320 → 16,384 |
| Top-64 sparse target | 260 B/token | vs 65,536 B for dense fp32 |

## Three architecture pivots

1. **Quality-first critical path.** Hardware at ≥1 tok/s is PHYS-demonstrated for this geometry. Evaluate the existing 16K students (SCO-339) before more teacher, simulator or review work. Kill or pivot: coherent on fewer than 10/20 public-safe prompts → spend GPU time on longer training of the better arm, not on teacher qualification.
2. **Fit by measurement against the owner's stretch tier.** A real champion-shaped ROM (SCO-303) replaces analytic strict-tier deltas and NOBITS layouts. Keep the champion if high-water ≤ 8,357,228 B and ≤ 1,000 ms/token. At 1,000–1,150 ms apply measured levers. Above that, switch to dense 16K.
3. **v1 demo is non-speculative M=1 on the measured CDB3-class streamed geometry. MoE stays only if it pays at 16K.** Gate: MoE beats dense by ≤ −0.0079 nats (the A2 rule) at ≤ 1,000 ms/token. Speculation is a post-v1, dense-only lever.

## Matched alternatives and thresholds

| Candidate | Nearest PHYS evidence | Quality evidence | Keep if | Drop if |
|---|---|---|---|---|
| A. Champion: CDB3-MoE 16K (E10 F640 + shared 704, rank-128 head, SD Engram) | A2 synthetic ~0.88–0.95 s/token; MoE-8 748 ms CPU-tail-bound | 16K CE/KD exist, unevaluated; 8K MoE beats dense by 0.025 (one seed) | SCO-303 ≤1,000 ms and ≤8,357,228 B; SCO-339 MoE gain holds | >1,150 ms, or high-water > 8,388,608 B |
| B. CDB3-dense 16K (F1344, rank-128 head, SD Engram) | CDB3 835.5 ms + ~6–12 ms head delta (L264) | 8K dense −0.025 vs MoE | A fails timing or fit | Quality gap > 0.05 nats vs A |
| C. L110-class small looped core + SD Engram | Trained, 433.4 ms, 6.89 MiB, tokens matched | 8K NLL 3.29 at 1B | Demo fallback, or if A/B text is incoherent and C's is not | Outside owner capacity-first policy otherwise |

Mamba2 and diffusion lanes stay research-only (SCO-142/143/193/194 done). No evidence promotes them into v1.

## Teacher 248,320 → 16K adjudication

Opus and GPT-6 give the correct target contract, and Argon's trie subtraction is equivalent. The target is the first completed student token under canonical tokenization: marginalize over teacher continuations, with token healing at mid-token boundaries and EOS as a byteless category. Store top-K plus residual. DeepSeek's "64 tokens per byte" reading misunderstands cylinders, and GLM-xhigh declined the question. The existing SCO-301 projection already conserves residual mass and separates Qwen EOS 248044 from the end-of-turn marker 248046. The open question is empirical: does KD beat CE at 16K? SCO-339 gate 1 answers it.
