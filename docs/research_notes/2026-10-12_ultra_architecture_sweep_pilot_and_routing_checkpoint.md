# Tensor64 / Ultra: nine-arm training sweep, matched KV and MoE capacity checkpoint

Date: October 12, 2026 (Mac Pro local wall clock still Oct 11). Private-research-only owner authorization from commit `792cf15`. This increment continues from `88fa47b`. No raw source, weights, eval text or heldout text committed or released.

## Verified live status

- Both hosts online. Mac Pro original series journal:
  `/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_v1_20261011/series_20261011_v1.jsonl`.
- **9 of 9 architecture canaries** passed their 48-step (98,304-token) training and INT4 QAT smoke tests, with successful exit receipts and final checkpoints.
- The original guarded series progressed automatically through its matched 1,000-step, 8,192,000-token studies. A1 and A2 are independently **exit-zero complete**; R5 5-pass was still training (~700/1000 steps) at the most recent checkpoint before this document. Subsequent R6, E1 and M3 pilots are configured in the existing runner but must not be reported completed until their receipts say so.
- Live agent models and other hosts not interrupted. Mac Pro free RAM observed ~42-45% during pilots. WRX80 GPU unchanged at about 10.4 GiB allocated, 13.7 GiB free, llama-swap and gateway still present. Tape/N64 hardware untouched.
- `experiments/t64_quality/audit_ultra_architecture_sweep.py`: read-only pinned queue/persona, per-job arch/argument and receipt verification, optional checkpoint SHA hashing, 256-token physical memory estimate, model parameters and metric integrity. `docs/research_notes/2026-10-12_architecture_sweep_live_audit_v2.json` records a timestamp-specific snapshot, **not** a final current-state claim.
- All 120/40 immutable Ultra evaluation fixtures and the still-unapproved SFT Stage-00 remain outside model training. Current trainer uses the pinned legacy synthesized retro persona corpus.

## Nine 48-step canary results (smoke tests, not quality rankings)

| Arm | Host training tokens/s | FineWeb NLL (exploratory) | Expert assignment drop, training | Outcome |
| --- | ---: | ---: | ---: | --- |
| A1 3-pass unshared KV | 25,205 | 7.9674 | n/a | 48/48, exit 0 |
| A2 3-pass shared KV | 24,143 | 7.5354 | n/a | 48/48, exit 0 |
| R5 5-pass shared KV | 17,005 | 7.5486 | n/a | 48/48, exit 0 |
| R6 6-pass shared KV | 15,106 | 7.5745 | n/a | 48/48, exit 0 |
| E1 Engram-only shared KV | 13,391 | 7.4928 | n/a | 48/48, exit 0 |
| M1 Top-1 MoE per-step | 3,749 | 7.4011 | 26.53% | 48/48, exit 0 |
| M2 Top-2 MoE per-step | 3,877 | 7.3277 | 35.54% | 48/48, exit 0 |
| M3 Top-2 MoE per-layer | 5,464 | 7.3179 | 24.66% | 48/48, exit 0 |
| H1 Engram + Top-1 MoE per-layer | 5,141 | 7.4044 | 7.84% | 48/48, exit 0 |

The M3 MoE-only arm has the least drop among M1/M2/M3 on these final canary observations and was selected by the **pre-existing** series policy, not retrofitted to this report. H1's lower drop **cannot** be attributed solely to Engram: top-k and router mode also differ. H1's Engram gate recovered to 0.6043 at its final step, after a transient near-zero mid-run reading.

## First matched 1,000-step pilots: A1 versus A2 (both verified complete)

Both had the same tokenizer, exact frozen private training source binaries and retro persona copy (SHA-bound), seed 1996, source mix, 8,192,000 training tokens, QAT at step 750 and equal evaluation-token caps.

| Metric | A1 3-pass unshared | A2 3-pass shared | A2 minus A1 |
| --- | ---: | ---: | ---: |
| FineWeb validation NLL | 5.4957 | 5.3371 | **-0.1586** |
| TinyStories NLL **contaminated** | 3.4887 | 3.2953 | -0.1934 |
| Instruct NLL **contaminated** | 4.4805 | 4.2629 | -0.2176 |
| Cumulative host train tokens/sec | 34,428 | 35,839 | **+4.1%** |
| Legacy persona score | 29.8 | 31.2 | +1.4 points |
| Resident KV at 256 tokens | 786,432 bytes | 262,144 bytes | **-66.7%** |

Interpretation: **shared KV is provisionally preferred**: improved exploratory FineWeb NLL and lower resident KV cost at equal learning-token budget. This is one seed and the original binary heldouts are not independently verified. Neither FineWeb nor any 15-prompt legacy persona evaluation may be called uncontaminated gold. Re-run on independent source-family heldouts before a model quality verdict.

## Controlled CPU capacity sensitivity of four frozen MoE canary checkpoints

`experiments/t64_quality/probe_ultra_moe_capacity.py` loads the exact receipt-hash-verified canary `final.pt` into CPU memory, *never modifies weights or files*, disables QAT, runs the same frozen pinned FineWeb 4x128-token batch at 1.5/2/3/4 training capacity factors (with `torch.no_grad()`), and verifies zero routing assignment drop in uncapped **eval mode**.

| Frozen checkpoint / expert-drop fraction | Cap 1.5 | Cap 2 | Cap 3 | Cap 4 |
| --- | ---: | ---: | ---: | ---: |
| M1, Top-1 per-step | 30.94% | 19.37% | 6.58% | 2.56% |
| M2, Top-2 per-step | 37.01% | 26.77% | 15.06% | 9.67% |
| M3, Top-2 per-layer | 29.32% | 21.51% | 12.50% | 8.08% |
| H1, Engram+Top-1 per-layer | 11.72% | 5.42% | 0.73% | 0.00% |

Stored metadata-only report: `docs/research_notes/2026-10-12_moe_capacity_cpu_probe_all_v1.json`.

**Causal caveat:** This is a different, smaller minibatch than live training (4x128 instead of 32x256), no gradient updates, no QAT and only checkpoint weights. As a capacity mechanics check, drop decreases with factor and inference is uncapped. It does **not** establish better quality, capacity-dependent performance at full training batch, or that 3.0 is optimal; controlled retraining is warranted. The existing series is never modified or interrupted for this test.

## Physical N64 constraints, *analytical* only, 256-token hot KV

From each frozen canary `run_meta.json` analytical footprint. RDRAM headroom is only a sum of modeled weights+KV+expert/core double buffers subtracted from 8 MiB; **actual runtime stack, working buffers, cartridge access and fragmentation are not included**.

| Model | Modeled tok/s current kernels | Remaining RDRAM before runtime | Streamed MB/token |
| --- | ---: | ---: | ---: |
| A2 shared KV 3-pass | 1.28 | 2.31 MiB | 2.11 |
| R5 shared KV 5-pass | 0.78 | 2.30 MiB | 2.11 |
| R6 shared KV 6-pass | 0.65 | 2.29 MiB | 2.11 |
| E1 Engram shared KV | 1.27 | 2.05 MiB | 2.11 |
| M3 Top-2 per-layer | 1.12 | 1.05 MiB | 4.49 |
| H1 Engram+Top-1 | 1.19 | 1.36 MiB | 3.30 |

Engram variants additionally require about **512 MiB of MicroSD data**, separate from modeled SC64 SDRAM. Do NOT equate an analytical 64MiB SC64 SDRAM fit with a verified 64MiB cartridge ROM image. 5/6 full loops currently fail the **1.0–1.5 N64 tok/s target** absent kernel acceleration. Elastic depth 3-to-6 can retain a fast 3-pass normal setting and opt in to slower thinking loops on hard questions, but requires training and native validation.

## Prepared but **not launched** follow-on ablation queue

The new `experiments/t64_quality/prepare_ultra_architecture_followon.py` and create-only `docs/research_notes/2026-10-12_private_arch_followon_{canary,pilot}_v1.json` define:
- F1 Engram+Top1 route-tied, cap1.5 (matched control), F2 same with cap3;
- F3 Top2 MoE route-tied cap3; F4 Top1 MoE route-tied cap3;
- F5 elastic depth 3-6; F6 elastic depth 3-6 with embedding reinjection gate.

Their launcher refuses to run until the original journal has the `SERIES_COMPLETED` terminal event, rejects overlapping active T64-CS training and low free RAM, refuses occupied output directories, checks unchanged queue and owner-private training authorization, and requires a completed matching follow-on canary before any follow-on pilot.

## Next autonomous increment

1. Verify original series final journal and independently hash model receipts. Finish any in-progress R5/R6/E1/M3 pilot without competing with it; stop on failure and preserve logs.
2. Use the new read-only audit to compare all matched pilots; do not rank models from contaminated TinyStories/instruct validation.
3. After original series passes, launch bounded F1/F2 capacity control and F5 elastic recurrence **canaries first**, one at a time; only escalate to 1,000-step pilots on evidence and host resource checks.
4. Build and freeze truly source-disjoint validation using record-level source revisions/IDs and no overlap. Separately test Ultra's embodied N64 persona and serious/boundary tone without training on locked tests.
5. Profile empirical N64 kernel throughput and SC64 SD/cartridge memory for finalist configurations. Do not present analytical speeds as hardware measurements or declare a production winner.

## Addendum: later matched R5 completion and causal Engram ablation

R5 five-pass shared-KV pilot **completed 1,000/1,000 steps with exit zero** after the initial checkpoint was written: FineWeb NLL **5.1715** versus A2 three-pass **5.3371** (improvement **0.1656** on the exploratory validation); legacy persona score **32.1** versus **31.2**; host training throughput **22,727** versus **35,839 tokens/s**. It consumes 8.192M learning tokens just like A2, but performs more recurrent compute. Its analytical native rate is **0.78 tok/s**, below owner target. The guarded series subsequently started R6 six-pass; it must independently finish to be considered verified.

An additional controlled **CPU Engram-on/Engram-off ablation** used the *same* exact SHA-verified frozen 48-step canary checkpoints, saved QAT mode, and a pinned legacy FineWeb validation minibatch of 2×128 tokens:

| Frozen checkpoint | Engram on NLL | Engram disabled NLL | Disabled minus enabled, positive means Engram helped |
| --- | ---: | ---: | ---: |
| E1 Engram-only | 7.69811 | 7.69804 | **-0.00007** |
| H1 Engram+Top1 MoE | 7.59664 | 7.59257 | **-0.00407** |

The logits do change, so the Engram path is active, but on this small sample at 48 training steps retrieval **does not improve next-token NLL**. The H1 result is slightly worse with Engram. These are tiny, very early checkpoints, no training updates, and sampled legacy validation, **not proof Engram is intrinsically unhelpful**. Re-run this causal ablation on the mature E1 pilot, with additional independently sourced holdouts and confidence intervals, before spending additional substantial compute on the hybrid.

Tool: `experiments/t64_quality/probe_ultra_engram_causal_ablation.py` and result `docs/research_notes/2026-10-12_engram_causal_ablation_frozen_canaries_v1.json`. Only numeric metadata was written to Git; source text and checkpoints remained private.
