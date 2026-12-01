# Tensor64 independent development vision — GLM medium (SCO-343)

**Author and provenance.** GLM-5.3 Flash Maya-L on Mac Pro Maya Metal (`maya-metal/glm-5.3-flash-maya-l`), Paperclip execution run `3e2c83ea-86c5-4e79-8f5a-cc225ea6390e`, 2026-10-31 Pacific / 2026-11-01 UTC. Requested effort `medium`; the Maya template maps this variant to native reasoning `high`. Route corroboration: this report was produced by the live local engine during this run — a saved configuration label alone would not prove execution. Shared assignment brief SHA-256 `ce1e37a9c5f3604bbf5f7094da297c39656af5d05075e203bf63fba4283dcc27` verified before reading.

**Sources actually read.** Paperclip AGENTS.md and README.txt; Tensor64 AGENTS.md and SPEC.md (original checkout `/Volumes/NVM/AI_Coding_Projects/Tensor64`, HEAD `1ea4c64f`); the complete SCO-335 evidence set — senior-adjudication v1/v2, senior-retrospective v1/v2, senior-restack-plan v1/v2, senior-restack-execution-receipt v1/v2, senior-restack-crosswalk v1/v2 with the 128-row JSON crosswalk — via SHA-verified local copies under `senior-review-20261031/restack/`; Neural Composer/Life/Visualizer definitions in `docs/PARKED.md` and the research notes. I did not read the DeepSeek vision report and did not consult any other model's output before finishing. This is an independent vision. I did not redo the adjudication and did not restack anything.

**Evidence classes.** PHYS = physical N64 console measurement. HOST = tests, code, checkpoints, agent traces. SIM = calibrated simulator. ANALYTIC = reproducible arithmetic under stated assumptions. ADVICE = architecture proposal without measurement. I do not treat Stage A opinions equally and I preserve the class distinction throughout.

**Glossary (no undefined codenames).** CDB3 = the champion 5×2×2 d512 sparse/MoE model geometry. L110 = the trained 8K-vocabulary looped-core model that ran on the console. CE = cross-entropy training; KD = knowledge-distillation training from a teacher. BPB = bits per byte (a quality metric). ABI = the packed numerical contract between trained weights and the console runtime. High-water (HWM) = peak measured memory usage of a ROM build. SC64 = the SummerCart64 cartridge. t64calc = the Tensor64 Go calculator at `tools/t64calc`. G1/G2/G3 = the demo/quality/physical gates defined in the SCO-335 restack plan. SCO-N = Paperclip issue numbers.

## Executive verdict

1. **The hardware question is answered; the quality question is not.** A trained 8K L110+Engram model generated on the physical console at 433.4 ms/token (2.31 tok/s) in 6.89 MiB with 160/160 host-matching tokens (PHYS, decision ledger L47/L59), and a champion-shaped synthetic CDB3 model with real SD Engram measured 835.50 ms/token (1.197 tok/s) with strict verifier n=3 and high-water 8,126,704 B (PHYS, L385). What nobody has measured is whether the two finished 16K champion students (SCO-165, 200,015,872 positions each) produce coherent public-safe text. The single most valuable next action is to run their prepared evaluation (SCO-339), not to write another review or another speculative verification.
2. **Fit is decided by measurement against the owner's approved stretch tier, not by analytic strict-tier deltas.** Strict 7,597,480 B is a soft historical comparison tier; the owner approved a +10% stretch tier of 8,357,228 B (L231); the hard physical bound is 8,388,608 B. The synthetic CDB3 peak of 8,126,704 B sits 230,524 B below stretch. The missing artifact is a byte-exact build of a *trained* 16K export with a measured high-water (SCO-303 gate).
3. **The packed numerical ABI is the real unowned technical blocker for 16K console text.** SCO-173 (N1) closed done with a negative verdict ("parity FAILS, ABI MISSING"); SCO-340's fixed-route check (delta 0.00898552, 0 flips in 1,200 decisions) compares two paths through the same PyTorch graph and is not independent packed/RSP parity. The 704-value quantization regression (5581 vs 5580 rounded-reciprocal discrepancy) is the current discriminating fixture.
4. **Agent-tool improvements are the cheapest available wins.** The retrospective measured 43% (DeepSeek) and 35% (GLM xhigh) of visible reasoning characters on arithmetic lines while a shell calculator was reachable but unused; `tools/t64calc` exists with passing regression tests covering the three reviewer arithmetic errors; SCO-341's A/B is still open after an accidentally tool-forbidding baseline arm ended in `ECONNRESET`. Adopt calculator-and-tool wording in route-specific agent instructions now, and let SCO-341 measure whether it improves decisions before claiming a productivity win.

## Verified evidence base the vision may assume

| Class | Fact | Source |
|---|---|---|
| PHYS | Trained L110 on console: 433.4 ms/token, 6.89 MiB, 160/160 host-matched tokens | ledger L47, L59 |
| PHYS | Champion-shaped synthetic CDB3 + real SD Engram: 835.50 ms/token, strict n=3, HWM 8,126,704 B | L385 |
| PHYS | Production INT4 GEMV 120.66–129.4 MMAC/s; one-tile-per-command drivers 28–29 MMAC/s | L60, L178 |
| PHYS | PI 14.72 MB/s at PWD5 (1 MiB); 19.46 MB/s fast, byte-exact over 128 MiB | L178, L381 |
| PHYS | MoE-8 expert streaming bit-exact, 93.37 ms/expert load, 748 ms total (CPU-tail-bound) | L357 |
| PHYS | SD 512 B random read 793 µs, stalls during PI DMA | L165 |
| SIM | Event simulator predicts held-out whole-token deltas within 0.22–0.25% | L378–L385 |
| HOST | 16K CE and KD students trained 202M positions; never evaluated; SCO-228 prepared eval never run | SCO-165, SCO-228, SCO-339 |
| HOST | SCO-339 verified checkpoint identities, tokenizer round-trip, bounded CPU forward runs; no BPB comparison, no 20×128 text, no packed parity | SCO-339 |
| HOST | SCO-303: attention RSP microcode processes only 128 positions and ignores the passed context count; two-pass decomposition passes 4 HOST tests, not integrated | SCO-303 |
| HOST | SCO-340: same-graph CE check 0.00898552 delta, 0 flips/1,200; not packed parity; 704-value regression added | SCO-340 |
| ANALYTIC | Strict 7,597,480 B; stretch 8,357,228 B; physical 8,388,608 B; ctx128 streamed single-bank +20,976 B over strict; ctx256 resident/double 9,551,768 B (infeasible) | L231, adjudication v1/v2 |
| ANALYTIC | Streamed PI scenario ≈14,795,024 B/token → 0.760279 s at 19.46 MB/s; 2 tok/s needs 29.59 MB/s (above every measured PI setting) | t64calc, receipt SHA `fd5e7024…` |
| ANALYTIC | Champion projection 56,557,568 MACs/token = 3,452 tiles; RSP compute-only 0.468735 s at 120.66 MMAC/s; PI-bound on CDB3, not additive | t64calc |
| ANALYTIC | Teacher vocabulary 248,320 → 16,384 (15.16×); top-32 target projection retains 91.56% mean mass | SCO-301 |
| POLICY | Owner: capacity first; fully resident dense models excluded from the candidate portfolio; ≥1.0 tok/s target, stretch 2.0; 256-token resident hot KV | SPEC.md, USER_REQUIREMENTS.md |
## 3-month horizon

### Next 30 days (decision gates, per the standing restack plan v2)

| Rank | Work | Gate / pivot |
|---|---|---|
| P0 | SCO-339: after the Nov 1 11:08 Pacific nvlddmkm hardware record ages out, acquire fresh WRX per-GPU admission for a genuinely free 4090 (20 GiB E: floor) and run the hash-pinned 16K CE vs KD paired BPB scorer with CIs, 20 public-safe prompts ×128 tokens, an 8K control, and a packed-path route-flip diagnostic | **G2:** KD must beat CE by ≥0.005 bits/byte in the registered direction before any teacher expansion; 16K must stay within +2% of the matched 8K BPB to keep the 16K tokenizer; fewer than 10/20 coherent → pause teacher work and extend the better student or a dense CE control |
| P0 | SCO-292: bind the exact trained L110 image and tokenizer, prove deterministic host replay, then ≤3 authorized physical sessions with `sc64_session`, 5 prompts ×≥128 committed tokens; ROM readback happens before any `--reboot` | **G1:** ≥1.0 committed tok/s, 100% host replay match, HWM within the approved tier, coherent text on ≥3/5 prompts; otherwise classify the binding constraint as quality, ABI or physical |
| P0 | SCO-340: CPU-only compiled packed oracle vs an independent RSP emulator/oracle, explicit Q15 scale/rounding/tie rules and per-layer route+CRC logging; 20 public prompts ×64 tokens | **ABI gate:** zero unexplained route/token/state mismatch over 1,280 token steps and all known corner cases; the same-PyTorch-graph check does not satisfy this |
| P0 | SCO-303: integrate the tested two-pass ctx256 RSP attention, joint MoE-route+real-Engram replay, rank-128 16K streamed head, exact lifetime/linker map; then ≤3 accepted physical sessions | **G3:** measured high-water ≤8,357,228 B and ≤1,000 ms/token keeps the champion; 1,000–1,150 ms triggers measured levers; >1,150 ms or >8,388,608 B triggers a matched dense 16K v1 decision |
| P1 | SCO-342/335: publish the single source-bound G1–G3 gate table (PASS/FAIL/UNMEASURED with artifact hashes) by Nov 7 | No fake scientific completion from issue statuses |
| P1 | SCO-301/309: prepare bounded teacher target manifests, healing and exact categorical mapping on CPU; GPU scorer only after G2 demonstrates need | Normalized mass 1±1e-6 on qualified rows; EOS/prefix tests; cancel teacher expansion if KD fails the CE threshold |
| P2 | SCO-341: Qwen slot readiness check first; corrected 8-question × 2 arms × 2 repeats A/B; no reuse of the invalid baseline | Adopt if ≥2/8 accuracy gain or ≥25% output-token cut at equal correctness; otherwise explicitly retire |

**Days 30–90.** Carry the winning arm forward: export the better 16K student under the fixed ABI and run it on the console (SCO-292 phase 2, same acceptance as P1, requires G2 pass and the ABI gate). Assemble the demo: VI text rendering using the measured graphics interleave (L374) and long-run durability with Sol N8's harness (SCO-180) over ≥1,024 tokens across context turnover, gate at sustained ≥1.0 committed tok/s with zero corruption. Open the post-v1 lever study only after demo assembly: dense-only M=2 verification replay (ANALYTIC ≈1.56 tok/s at 1.276 acceptance) and route-once-per-group for MoE. If SCO-341 passes, roll the harness template change out one host or provider at a time.

## 6-month horizon

- **Capacity-first scaling by measurement.** The largest, most capable model that still holds ≥1.0 tok/s on the console, per owner priority. Attack the 1,000–1,150 ms band with measured levers only: SD Engram placement (worth a measured ~9.9 ms on CDB3), PI rung tuning within the byte-exact 19.46 MB/s setting, code-layout movement validated against the SOL6 caution (a layout change alone cost ~20 ms and the proposed kernel ran slower). Stretch 2.0 tok/s requires 29.59 MB/s of PI bandwidth, above every measured setting — treat it as a research target, not a plan of record.
- **Demo productization.** Convention-ready persona and public-safe evaluation: coherent ≥15/20 and factual ≥12/20 on the frozen public prompt set; source-disjoint conversational/factual/persona panels; tokenizer character efficiency reported alongside committed tokens/s and bytes/s.
- **SummerCart64 platform research (read-only first, then bounded gateware/firmware experiments with recovery).** Profiling counters, debug trace capture, USB/FTDI timing characterization, and compact host helpers with the existing watchdog/park-ROM recovery pattern. Goal: make every console experiment cheaper to stage, capture and restore, so frequent safe automated batches become the default instead of hand-staged sessions.
- **Memory-tier layout as a standing discipline.** Maintain the byte ledger across CPU/RSP DMEM/IMEM/RDRAM/cart SDRAM/flash/SD/host with code banking and overlay plans for libraries and debugging, exact buffer lifetimes (including 20+ KV and rollback lifetimes), and DMA alignment/coherency constraints verified per tier. No linker-placeholder fits accepted as real.
- **Teacher/education expansion** if G2 passed: convention education and teacher data (SCO-309) with distillation as effectively as possible rather than plain cross-entropy, keeping the Lightning CE control as the matched baseline.

## 12-month horizon

- **Neural Visualizer coexistence, when capacity is plentiful.** The single 256×240 16-bit framebuffer is already priced into CDB3's 950.990 ms result; moving graphics, Z-buffering, higher resolution and concurrent RDP traffic are not. A frozen physical A/B should compare decode-only, VI-only and representative rendering while asserting high-water, bank placement, buffer ownership and token output CRC. The final question is whether the visualizer consumes the ~270,736 B present slack or requires memory reclamation; a triple+Z layout does not fit as measured. Any reduction from blanking VI is a presentation tradeoff, not free performance.
- **Neural Composer revive decision (owner-gated).** Parked state: host fixed-point export meets held-out tolerance; a composed full GRU step gives exact hidden states and Q12 logits in Ares via the 8x64 signed-INT8 RSP GEMV (740 GEMV tiles, zero mismatches); six native audio ROM variants are built; physical N64 timing, sustained audio and RSP-queue coexistence are unmeasured; NES-MDB rights clearance is not established. Revive trigger remains the owner naming it as a goal, or an independent stereo capture input existing while the console is free of `n64-runtime` fault work. First step: the physical S0/RSP0 audio capture and underrun test under the SC64 lock.
- **Architecture portfolio decision from measured evidence.** Compare sparse conditional (CDB3-MoE), dense shared-loop, Mamba2 and diffusion candidates by measured or calibrated end-to-end throughput, quality, capacity and overlap. Mamba2 and diffusion lanes stay research-only (SCO-142/143/193/194 done); no evidence currently promotes them into v1. The 1.276 acceptance number belongs to the Dory-4B replay, not the N64 student.
- **Project self-optimization and orchestration research.** Continue Paperclip and orchestration-framework research with bounded experiments: throughput/quota-aware routing across diverse agents (local Maya/DeepSeek/Qwen plus subscription Codex/Claude at different effort levels), opportunistic use of idle capacity (pcq recommend/opportunities as read-only audits, never auto-dispatch), and recovery patterns that avoid the `deliberate_wait_without_target` trap observed in SCO-292/303/340. Validate private-project membership and invokability before assigning owners to private projects — the SCO-342 nonmember-owner failures are the preserved negative receipt.
- **Future comparison of Projects/Missions/Slices vs long-lived agents with explicit managed goals.** Compare on measured outcomes: handoff loss, duplicate work, time-to-decision, context cost. Explicitly **no organizational restack yet**; this remains a future comparison to run after the current gates report.

## Autonomy and operator communication

- **Continue-by-default:** agents proceed with authorized reversible work without re-asking; irreversible and outward-facing actions stop for the owner.
- **4-hour batched operator updates** during long work, with missed-update roll-forward; no telemetry-comments that can wake models unrequested.
- **≤4 intelligible questions** at a real pivot only (spend, irreversible, outward-facing, taste), recommended option first with the consequence of each.
- **Clear tradeoffs and no undefined codenames**; every gate states its pass/fail and its pivot.
## Top 10 investments, ranked by evidence / value / cost

| # | Investment | Evidence class | Value | Cost | Smallest experiment that falsifies or proves it |
|---|---|---|---|---|---|
| 1 | Run the prepared 16K CE/KD evaluation (SCO-339) | HOST → quality number | Highest: converts two finished students into the program's first 16K quality number and answers KD-vs-CE | 1× 4090 ≤4 h, not GPU2 | The paired BPB scorer with CIs already prepared in SCO-228, hash-pinned |
| 2 | Byte-exact trained 16K export + measured high-water ROM (SCO-303) | PHYS | Decides fit by measurement against stretch instead of analytic deltas | CPU builds + SC64 lock sessions (≤3) | Champion-shaped ROM ctx128/256, n=3 at fast PI |
| 3 | Independent packed/RSP ABI oracle (SCO-340) | HOST | Unlocks 16K console text; closes the unowned negative N1 verdict | CPU-only | 20 public prompts ×64 tokens, zero unexplained mismatch; 704-value regression |
| 4 | Trained 8K text on the console with 100% host replay (SCO-292 P1) | PHYS | Proves the full trained path end-to-end; G1 | ≤3 SC64 sessions | 5×≥128 committed tokens, replay-identical |
| 5 | Calculator/tool-use wording in agent instructions, measured by SCO-341 | HOST | Cheap cross-agent correctness gain; directly addresses the owner's observation | Zero GPU; Mac Qwen slot ≤32 runs | 8-question × 2 arms × 2 repeats A/B |
| 6 | Teacher qualification and 16K targets (SCO-301/309) | HOST-GPU | Gates the education/teacher mission; only if G2 shows KD helps | 1× 4090 + fresh admission | Normalized-mass 1±1e-6 manifest; one-run authorization |
| 7 | Measured lever study for the 1,000–1,150 ms band (SD placement, PI rung, code layout) | PHYS | Converts near-miss timing into ≥1.0 tok/s on the champion | SC64 lock, small ROM builds | One console A/B per lever, n≥3, byte-ledger asserted |
| 8 | Event simulator maintenance and held-out validation extension | SIM | Keeps what-if and CP-SAT search trustworthy (0.22–0.25% held-out) | CPU | Replay each new physical rung against the simulator and score it |
| 9 | Demo assembly: VI rendering + long-run durability (Sol N8 harness) | PHYS | The convention deliverable itself | SC64 lock, ≥1,024 tokens | Sustained ≥1.0 committed tok/s, zero corruption, context turnover |
| 10 | SummerCart64 profiling/counters/trace-capture research with compact host helpers | PHYS/HOST | Makes every future experiment cheaper and safer; recovery-first | Read-only first, then bounded firmware work | One counter/trace capture rung with exact ROM/config/raw evidence and restoration |

**Ranking rationale.** Items 1–4 are the existing restack's P0 slices and dominate on decision leverage per unit cost: each converts an unmeasured claim into a measured one using artifacts that already exist. Item 5 is the cheapest experiment in the portfolio. Items 6–8 are gated or supporting. Items 9–10 build the product and the platform once the gates report. No investment here is a new review round; the retrospective's rule stands — no new architecture review until SCO-339 and SCO-303 report.

## Resource requirements and safety

- **Hardware:** 1–2× WRX RTX 4090 with fresh named-GPU admission per launch, 20 GiB E: reserve floor, verified driver health; an `nvlddmkm` record inside 24 h is a hardware-safety gate that is never overridden. One heavyweight model per host. The physical console serializes on the SC64 lock with bounded queueing, watchdog hold-timeout, ROM readback before reboot, park ROM on exit, and private raw capture with exact SHA and restoration.
- **Models and providers:** no unapproved paid service or paid inference; disabled budget caps are not authorization. Local Maya/DeepSeek/Qwen routes and existing subscription profiles are used as saved; a configured model is not a verified one — launch receipts corroborate.
- **Data and evidence:** physical, HOST, SIM and ANALYTIC results stay distinct rows in every gate; raw measurements and failed runs are preserved; training data remain `UNCLEAN` under owner-accepted residual leakage; the protected lockbox is excluded and never scored; held-out and locked evaluations never train.
- **Credentials and structure:** Board credentials stay protected; no private-project membership broadening; no organizational restack; original reports and receipts are never edited.

## Milestones

| Date | Milestone |
|---|---|
| 2026-11-07 | Single source-bound G1–G3 gate table (PASS/FAIL/UNMEASURED with artifact hashes) |
| 2026-11-14 | SCO-341 A/B verdict or documented unreachable-slot stop; 30-day checkpoint |
| 2026-11-30 | Trained, coherent 16K physical generation or an explicit dense/pivot verdict (per plan v2 week 4) |
| +90 days | Demo assembly complete: VI rendering, ≥1,024-token durability, public-safe panel ≥15/20 coherent |
| +6 months | Capacity-first scaling report from measured levers; SummerCart64 profiling platform v1 |
| +12 months | Architecture portfolio decision from measured evidence; Neural Visualizer coexistence A/B; Neural Composer revive decision if owner-gated |

## Immediate actions (next 48 hours)

1. SCO-339: check WRX driver record aging and acquire fresh per-GPU admission for a free 4090; run the prepared paired BPB evaluation.
2. SCO-292: bind ROM readback before any `--reboot`; prove deterministic host replay of the trained L110 image before scheduling a physical session.
3. SCO-340: start the CPU-only packed/RSP oracle work on the 704-value regression; keep it out of the SC64 serialization.
4. SCO-341: verify Qwen slot readiness; if reachable, launch the corrected A/B; if not, record the stop without grabbing the slot.
5. Publish the Nov 7 gate-table skeleton with UNMEASURED placeholders so progress is visible before the first gate reports.

## Falsifiability statement

This vision is falsifiable at each named gate: G1 fails if a trained console session does not sustain ≥1.0 committed tok/s with 100% host replay; G2 fails if KD does not beat CE by ≥0.005 bits/byte at 16K or the 16K tokenizer drifts beyond +2% of the 8K BPB; G3 fails if the measured high-water exceeds 8,357,228 B or time exceeds 1,150 ms/token without a lever recovering it; the ABI gate fails on any unexplained route/token/state mismatch; SCO-341 fails if the A/B shows no ≥2/8 accuracy gain or ≥25% token cut. If G2 and G3 both fail, the pivot is a matched dense 16K v1 decision with a fixed same-data/compute comparison — not more reviewers. Every claim above carries its evidence class, and reported measurements are not relabeled as independently repeated console captures.
