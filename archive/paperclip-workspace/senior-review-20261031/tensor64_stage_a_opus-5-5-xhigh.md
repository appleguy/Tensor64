---
review_stage: A
review_id: "tensor64-20261031-stage-a-opus-5-5-xhigh"
reviewer_model_requested: "Claude Opus 5.5"
reviewer_effort_requested: "xhigh"
reviewer_model_observed: "claude-opus-5-5"
reviewer_effort_observed: "xhigh"
provider_route_requested: "Anthropic Claude Code Cloud"
provider_route: "Anthropic Claude Code Cloud (CCR, environment_kind anthropic_cloud)"
provider_session_id: "session_01QMN4wYub1G9LoHj7F2m5ES"
packet_sha256: "4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6"
shared_baseline_prompt_sha256: "6d73e6b748cf3f80fb425b5ec2c88f41d3aadb60cb2c441aab05fc3698c04309"
paperclip_issue: "SCO-335"
paperclip_document_key: "senior-review-opus-5-5-xhigh-stage-a-v1"
report_status: complete
---

# Tensor64 Stage A — independent frozen-evidence architecture review

**Provenance.** Observed model/effort come from the provider session-metadata tool (CCR `get_session`, read twice this session): `session_context.model=claude-opus-5-5`, `session_context.effort_level=xhigh`, `external_metadata.last_served_model=claude-opus-5-5`, `configured_model=claude-opus-5-5`, which match the request (control-plane metadata, not self-identification). Packet: `/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/EVIDENCE_PACKET_v1.md` on Scotts-Mac-Pro.local via Desktop Commander; host `wc -c` = 38,369 and host `shasum -a 256` = `packet_sha256` (match); read in full (249 lines; its four `[excerpt trimmed]` markers are inside the packet). `L<n>` = packet line. `shared_baseline_prompt_sha256` is operator-supplied, not recomputed. No other technical evidence was read. Labels: **PHYS** (console observation; "second-hand" where the packet relays it), **HOST**, **SIM**, **ANALYTIC** (my arithmetic on packet numbers under stated assumptions), **ADVICE** (judgment). **UNKNOWN** = not established by the packet.

## Bottom line

1. No trained, useful student is evidenced (L18; E1 records one QAT step, L113). Quality is the largest risk, ahead of fit and speed.
2. ANALYTIC: with the packet's shapes and the PHYS-diagnostic Q6 tile medians, **RSP arithmetic alone is ≈0.51–1.00 s/token**; PI streaming of the 14,795,024 B scenario is **0.76–2.81 s/token** depending on which recorded PI rate is real. The current champion is at ~1.0–1.25 tok/s *at best* even with perfect overlap; the 2.0 stretch needs roughly half the MACs and bytes.
3. ANALYTIC: multi-position verification is a net loss while RSP-bound — M=2 costs 1.672× M=1 (L100–101) versus the only acceptance evidence, 1.276 tokens/verify (L89, different model). Drop speculation and the journal for v1.
4. The fit uncertainty is ~2.7 MB, not 20,976 B: the synthetic layout and the A2-anchored scenario disagree on non-weight state (§3). Measure it physically.
5. The largest unreconciled physical number is the PI rate: 5.27 MB/s (Astra, L177) vs 11.7–19.46 MB/s (Sol, L131–134).

## 1. Top five ranked critical-path decisions

**D1 — Bind the architecture to a measured per-layer service budget before more training.**
*Evidence.* Q6 32×512 medians (A schedule) 12,474 / 20,859.5 / 38,007.5 / 72,560 Count ticks at M=1/2/4/8 (PHYS diagnostic, acquisition unaccepted; L96–105); window includes group work and output SP-DMA (L105). Shapes: d=512, 5×2 physical layers × 2 loops = 20 layer applications, top-1 of 10 experts (width 640), shared FFN 704, rank-128 head (L205); KV rows 136 B (L219) ⇒ 128-wide K and V. ANALYTIC: one application = 2.03M MACs (two-matrix FFNs) to 2.72M (gated); Q/O width 512 and FFN gating are assumptions (UNKNOWN). At the M=1 gross rate (61.6 MMAC/s at nominal 46.875 MHz Count) that is 33–44 ms/application; at the marginal rate (≈8,594 ticks per extra position, linear fit of L100–103) 23–30 ms. ×20, plus head (2.16M MACs) and attention (2.6–5.2M MACs) ⇒ **0.51–1.00 s/token on RSP alone**.
*Experiment.* One physical ROM executing one complete champion layer application (router + attention + shared FFN + one expert) at real shapes with synthetic Q6 weights: mode (a) weights resident in RDRAM; mode (b) weights streamed over PI from SC64 into two RDRAM buffers while the RSP consumes (Astra, L158). Log PI, SP-DMA, RSP, CPU and makespan separately, plus output CRCs against the HOST reference. Prerequisite: fix the upload "permission denied" that left the prospective holdout without a timing point (L18).
*Signal.* (a) expected in 23–44 ms; (b)−(a) reveals whether PI is the exposed resource.
*Stop.* Zero CRC mismatches over ≥256 samples × 2 boots (the Q6 standard, L94); ≤3 working days after upload access. If (a) >40 ms (20×40 = 0.80 s + head/CPU), stop training the 2-loop d=512 champion and choose among: drop loop 2, route once per group (D5), smaller d, or faster kernel. If sustained PI at production block size is <14.8 MB/s, the 14,795,024 B/token scenario cannot make 1 tok/s — cut bytes.
*Pointers.* L18, L94–105, L158, L205, L219.

**D2 — Obtain an exact-architecture quality floor by CE-only training, decoupled from blocked teacher targets.**
*Evidence.* No useful trained student (L18, L113); teacher targets have numerical-tolerance and GPU-admission failures (L19); SCO-295/302/309 blocked (L22–34). The CE-control design and a seed-1996 run manifest exist (L56–68, L232) but no quality result is in the packet; whether that run completed is UNKNOWN.
*Experiment (ADVICE).* Train (or evaluate, if it exists) the CE-control champion and a dense control matched on D1-measured per-token service time, same re-tokenized text and tokenizer pin, QAT in deployed formats. Score on a freshly authored, public-safe, source-disjoint set (≥200 convention-domain prompts written after data freeze): held-out bits-per-byte, blind pairwise coherence/accuracy ratings, characters/token.
*Signal.* MoE+Engram must beat the dense control by a margin that pays for its complexity.
*Stop.* Owned GPUs only, ≤48 GPU-hours per arm (no paid compute without owner approval). Champion bits-per-byte gain <3% or blind preference <60% ⇒ freeze dense for v1. Neither arm ≥70% "coherent and on-topic" ⇒ pause N64 integration and revisit domain/size.
*Pointers.* L18–19, L22–34, L56–68, L113, L232.

**D3 — Ship v1 non-speculative: committed token = M=1 sampled token; no journal/rollback.**
*Evidence.* ANALYTIC from L100–103: when RSP-bound, break-even acceptance is 1.672 tokens/verify at k=2, 3.047 at k=4, 5.817 at k=8. The only acceptance evidence is 1.276 (HOST, Dory-4B prompt lookup, not the student; L89). The journal costs 21,760 staged + 21,760 undo + 8,192 metadata = 51,712 B (L219), none of it inside the 7,618,456 B scenario (L15: "before new scratch/journal"); N4 does not transact routes, gates, Engram history, logits, EOS or draft state (L195). Astra: M batched positions ≠ M accepted tokens (L179).
*Experiment.* HOST replay of the D2 student's own draft method (prompt lookup or MTP) on the public-safe prompts at k=2/4, combined with D1 service times.
*Signal.* Expect acceptance <1.67 at k=2.
*Stop.* Reopen speculation only if measured acceptance ≥1.1× the break-even implied by D1's measured marginal cost **and** PI is binding ((b)−(a) >30% of makespan). Byte effect: saves ≥51,712 B plus untracked transactional state.
*Pointers.* L15, L89, L100–103, L179, L195, L219.

**D4 — Resolve fit by a physical high-water measurement of the runtime skeleton.**
*Evidence.* A2-anchored ctx128/streamed-head/single-bank 7,618,456 B (+20,976 over strict) before journal/scratch (L15, L123, L201); synthetic linker extent 4,901,520 B with every reservation live in all phases (L219) but no real assets, stack/heap or lifecycle (L16). ANALYTIC: if both charge the same core stream (2,625,408), expert (495,360) and KV (348,160), they disagree on everything else — 4,149,528 B A2-implied vs 1,380,864 B synthetic placeholders. The itemized lifetime ledger is absent (L207 is a bare heading) and the 791,128 B physical-minus-strict reserve is unexplained — both UNKNOWN.
*Experiment.* ROM with real libdragon init, display, RSP microcode, decoder code and every v1 buffer at export sizes, zero weights; pattern-fill RAM, run 256 synthetic decode steps, read back peak heap, per-stack canary depth and highest touched address on hardware; compare to the linker map.
*Signal.* If high-water ≲5.5 MB, ~2 MB is free: spend it first on resident head (+≈1,089,792 B minus the UNKNOWN stream buffer; removes 56–207 ms/token PI), then a second expert bank (+495,360), then ctx256 (+348,160).
*Stop.* ≥2% measured margin (≤7,445,530 B) at ctx128; ≤2 days after the D1 build exists; over by >100 KB after removing optional buffers ⇒ architecture change. Derive required context from the demo script (persona prefix + prompt + reply) rather than defaulting to 128/256; Sol warns 128 may not meet the goal (L123).
*Pointers.* L15–16, L123, L201, L207, L219, L221.

**D5 — Make routing deterministic and prefetchable, or drop MoE for v1.**
*Evidence.* Q0.15 full model: 3/1,110 route assignments change; max dynamic-route logit difference 0.49472 vs ~0.01018 with fixed routes (≈49×) (L116). ANALYTIC: ≈5.4 flips per 100 tokens at 20 routing decisions/token. One expert = 495,360 B (L219) ⇒ 25.5–94.0 ms per cold load at 19.46–5.27 MB/s; 20 cold loads/token = 0.51–1.88 s. The route is unknown until the router runs, so prefetch needs lookahead (`moe_lookahead.py`, L146); N1 is not reported done.
*Experiment.* HOST with the D2 checkpoint (synthetic weights until then): (i) loop-1 vs loop-2 expert agreement; (ii) lookahead next-route prediction accuracy; (iii) flip rate under exact deployed rounding over 10k public tokens; (iv) bits-per-byte cost of forcing loop 2 to reuse loop-1 experts.
*Signal.* If route-once-per-group costs ≤1% bits-per-byte, adopt it: caps expert loads at 10/token and halves the flip surface.
*Stop.* Exposed expert stall (misses × 495,360 B ÷ D1's PI rate) >100 ms/token, or flips >0.05% after a QAT router with margin regularization ⇒ dense for v1. Parity contract: fixed routes bit-exact against the packed reference; dynamic routes may flip only where reference margin < a stated ε.
*Pointers.* L116, L144–150, L219, L131–134, L177.

## 2. Strongest objections to 16K MoE+Engram+rank-128, and alternatives

1. **Stacked unvalidated components (ADVICE).** MoE, Engram v2, weight-shared loops, an untied rank-128 head and QAT at once, with zero trained-quality evidence (L113) and no ablation showing that any component earns its bytes or MACs at this scale.
2. **Loops spend RSP.** They save only PI bytes, while D1 makes the RSP plausibly binding (ANALYTIC).
3. **Top-1 MoE converts cheap cart capacity into route-dependent PI stalls and parity risk** (L116, D5). The capacity argument (64 MiB cart, slow PI) is sound; the scheduling cost is unmeasured.
4. **Engram v2 cost is UNKNOWN.** Storage tier (cart SDRAM vs SD), lookups/token and SD random-read latency are not established; the 433,698,816 B SD placeholder's contents are not stated (L221); Engram history is outside N4 (L195).
5. **Rank-128 head is cheap** (2.16M MACs; 1,089,792 B cart span, L221) but a low-rank softmax bottleneck against a 248,320-token teacher is an UNKNOWN quality risk (test rank 128 vs 256 under CE); streaming it costs 56–207 ms/token.
6. **Tokens/s is tokenizer-gameable.** Report committed bytes/s too; mean bytes/token of the 16K tokenizer is UNKNOWN.

**Alternatives** (ADVICE; compare at equal *measured* per-token service time on the D1 harness, equal training tokens, data, tokenizer and eval):
- **A. Dense non-looped, streamed** — deterministic prefetch, simpler parity, lower capacity. Choose if D5 stalls or D2 shows <3% gain.
- **B. RDRAM-resident shared-loop dense core + cart-resident Engram/embedding** — removes PI weight streaming and the 5.27-vs-19.46 MB/s uncertainty; purely RSP-bound. Choose if D1 shows PI-bound and an Engram ablation shows large gains.
- **C. Champion minus loop 2, or routed once per group** — saves ≈0.23–0.44 s/token RSP (ANALYTIC) at UNKNOWN quality cost; the most direct path toward the 2.0 stretch.

## 3. Strict memory allocation and token-latency accounting

| RDRAM item (ctx128, 1 expert bank, streamed head) | Bytes | Class / source |
|---|---:|---|
| Physical / strict / stretch | 8,388,608 / 7,597,480 / 8,357,228 | L15 |
| Physical − strict reserve, purpose | 791,128 | UNKNOWN |
| Core stream buffer | 2,625,408 | HOST synthetic, L219 |
| Expert bank ×1 | 495,360 | HOST synthetic, L219 |
| Committed KV, 20 rings × 128 rows × 136 B | 348,160 | HOST/ANALYTIC, L125, L219 |
| Staged + undo KV + journal metadata | 21,760 + 21,760 + 8,192 | HOST; **0 in v1** (D3) |
| Code, data, bss, stacks, heap, framebuffer, tokenizer, activations, Engram, PI/head/SD buffers, other | 1,380,864 synthetic vs 4,149,528 A2-implied | UNKNOWN; needs PHYS (D4) |
| Total | 4,901,520 synthetic / 7,618,456 A2 (+20,976) | L219 / L15, L123 |
| Options: ctx256 / 2nd bank / resident head | +348,160 / +495,360 / +≈1,089,792 | ANALYTIC, L125, L219, L221 |

ADVICE: the synthetic map starts reservations at `0x80000010` (L219); a real image must preserve the low-memory vector/boot area, and the measured map must also charge RSP microcode and display buffers.

| Per committed token (M=1) | Value | Class |
|---|---|---|
| PI, 14,795,024 B scenario | 0.760 s @19.46, 0.798 @18.545, 1.002 @14.76, 1.265 @11.7, 2.808 @5.27 MB/s | ANALYTIC; rates are recorded settings (L131–134) or Astra's single 64 KiB rung at nominal Count conversion (L177). Composition of the 14.8 MB (per-loop expert reloads? Engram? head?) UNKNOWN |
| RSP arithmetic, 20 applications + head + attention | 0.51–1.00 s | ANALYTIC on PHYS-diagnostic medians (D1 assumptions) |
| SP-DMA | inside tile windows (L105); one 12,288 B Q6 tile ≈1,533 ticks at 375.8 MB/s | PHYS diagnostic / ANALYTIC |
| Expert cold load / head stream | 25.5–94.0 ms each / 56–207 ms | ANALYTIC |
| CPU: router, 16,384-way sampling, Engram hash, detokenize, render | UNKNOWN; reading 32 KiB fp16 logits uncached ≈1.7–3.3 ms at 19.18/9.98 MB/s (second-hand PHYS rates, L170) | ANALYTIC |
| Engram lookup; PI/SP/CPU contention | UNKNOWN; no arbitration law (L170–175) | — |
| Simulator | independent tick calibration worst residual 32.4732% = FAIL (L18) ⇒ SIM forecasts carry ≥±32% | SIM |

Composition: T_token ≈ max(exposed PI, RSP) + serial terms (CPU, route stalls, Engram) + contention. Best case max(0.76, 0.51) + UNKNOWN ≈ 0.8 s ⇒ ≤1.25 tok/s; middle case 0.8–1.0 tok/s; at 5.27 MB/s, 0.36 tok/s. The 2.0 stretch (≤0.5 s) needs ≤≈9.7 MB/token at 19.46 MB/s **and** ≤≈31M MACs at the gross rate (or a faster kernel). **Measured (PHYS diagnostic):** Q6 tile medians and the 256-sample zero-error result (L94–103); Astra's isolated SP/PI-rung/CPU rates are second-hand (L162). **Modeled:** every memory total and per-token time above. **Unsupported:** any present ≥1 tok/s claim, PI-rate extrapolation across block sizes (L177), and M batched positions = M tokens (L179). Metric (ADVICE): committed tokens *and* bytes per wall-clock second on hardware, sustained over ≥128 generated tokens, excluding prefill, with Count-derived seconds cross-checked against an external clock.

## 4. Teacher-to-student targets and model quality

- **Valid target (ANALYTIC).** At a student boundary after byte prefix x: p_S(s|x) = Σ_y p_T(y|x)·1[canonical student tokenization of x‖y emits s next]. This requires (i) token healing when x ends mid-teacher-token (back off to the last teacher boundary, constrain the residual bytes), (ii) continuation enumeration until each branch fixes the student token (up to max token length, including BPE merge lookahead), and (iii) EOS as a separate byteless category.
- **First-byte/prefix "cylinder" overlap is not a categorical.** Cylinders nest (" t" ⊃ " th" ⊃ " the"), so masses sum to more than 1; normalizing biases toward short tokens. Single-assignment (each teacher token → first student token of its own bytes) is a valid distribution but shifts mass to non-canonical short tokens wherever the canonical student token extends past the teacher token — lowering bytes/token and therefore useful text/s.
- **Acceptance tests (ADVICE).** Per-row Σp = 1 ± 1e-6 (fp64); enumerated mass median ≥0.98 and p5 ≥0.90, else hard label for that row; mean KL(stored‖full) ≤0.01 nats on a 1,000-row qualification sample; a 1% re-score on a quiet GPU matches within 1e-4 log-prob (addresses L19's overlapping admission); student chars/token within 5% of the canonical tokenization of the same text. Store top-32–64 student-space log-probs plus a residual bucket, never full 248,320-wide rows.
- **Stop semantics.** Map all teacher stop tokens (end-of-text, end-of-turn) to student EOS; check the generated-length distribution against the teacher; on N64 commit only at UTF-8 boundaries; demo stops at EOS or a token cap.
- **Numerical integrity.** QAT must use the deployed rounding (Q6 weights, INT8 KV, Q0.15 activations), router included (D5); N1 parity (L144–150) remains a gate for any N64 transcript presented as the model's output.
- **Data integrity.** UNCLEAN: 178 train + 4 validation lockbox hits unresolved; 297 + 2 lexical candidates excluded without disposition; semantic, near-duplicate, source-family and SFT scans incomplete (L195); the owner accepted the residual risk without certification (L58). No legacy-split metric can support a quality claim. Split by source family; screen teacher-generated curriculum against the lockbox and the new eval set, since the teacher can regurgitate.
- **Public-safe eval.** Newly authored post-freeze prompts (domain, persona, adversarial safety); blind raters; coherence and accuracy against a bounded-domain answer key; zero tolerance for safety violations. Score HOST-reference and N64 transcripts separately, because route flips make them diverge.
- **Tokenizer.** Re-tokenizing from text rather than reusing Q16 token-ID shards (L68) is correct; the current pin lives in a packet not included here (L60–62), so it is UNKNOWN and D2 must pin it.

## 5. Sol/Astra audit

| Claim or recommendation | Source | Stage A finding |
|---|---|---|
| No candidate yet combines quality, context, map, exact arithmetic and rate (Sol) | L74–76 | **Still true** (L18); the right framing |
| Post-fix Q6: 256 samples, zero errors, identical across boots (Sol) | L94 | **Done**; supersedes Astra's "A/S wrong, unstable at M≥2 ⇒ NO-GO" (L160) |
| Integrated PI/SP timing panel (Astra) | L158–183 | Gate now satisfied but **never run**: upload permission denied (L18) |
| 8/8 scenarios over strict (Sol) | L114 | Still true; closest +20,976 (L201) |
| KV definitions 348,160 vs 327,680 B, fp16 1,310,720 B (Sol) | L125 | **Mostly resolved**: linker 136 B rows ⇒ 348,160; the difference is 20,480 B metadata per 128 positions (ANALYTIC) |
| N1 packed numerical ABI (Sol) | L144–150 | **Not reported done; still critical** (D5) |
| Complete map/exporter, E2/E3 (Sol) | L114–115 | Partly done (SCO-303 ledger, synthetic linker, adapter); real exporter still missing (L227) |
| K/V journal coordinator (N4) | L187–195 | HOST prototype exists; doesn't cover routes/Engram/EOS; v1 shouldn't need it (D3) |
| Double-buffer PI in RDRAM, serial SP/RSP, separate service times (Astra) | L158 | **Valuable**; it is D1 mode (b) |
| M batched positions ≠ M tokens (Astra) | L179 | **Valuable**; quantified in D3 |
| PI rate 5.27 MB/s (Astra) vs 11.7–19.46 MB/s (Sol) | L177 vs L131–134 | **Unreconciled contradiction**; D1 measures the production-block rate |
| "No new work after 2026-10-29 18:00Z"; Dory-4B 1.276 acceptance | L140; L89 | Obsolete process constraint; acceptance correctly bounded by Sol but insufficient for speculation |

**New in this review (absent from both):** a per-token RSP arithmetic budget; the speculation break-even; the ~2.7 MB fit discrepancy; per-loop expert reload cost and route-once-per-group; non-canonical-token bias in projected KD; a bytes/s metric; Engram/SD latency as a first-order unknown.

*Stage A ends here. No Stage B work, other reviews, newer Paperclip discussion or post-freeze sources were consulted.*
