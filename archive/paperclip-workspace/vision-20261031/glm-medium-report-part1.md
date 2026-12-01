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
