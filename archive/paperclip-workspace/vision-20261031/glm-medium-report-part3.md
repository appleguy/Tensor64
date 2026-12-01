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
