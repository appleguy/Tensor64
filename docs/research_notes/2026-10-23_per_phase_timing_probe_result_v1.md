# Per-phase timing probe: where the teacher's time goes (Mac host, 2026-10-23)

What ran: the Mac Host Lead's window MH-ADM-20261023-02 (14:06-14:21 PDT): the same 1,271-window teacher scoring job as the earlier projection diagnostic, now with default-off per-phase timers. Raw responses and hashes: Private `evidence_20261023/per_phase_timing_probe_20261023/`. Patch and fixtures: Private `distillation_tokenizer_20261022/phase_timer_patch_20261023/`. All numbers are MEASURED-HOST (Mac Pro, MLX, this engine build); the rest is labelled ANALYTIC.

## Result (full run: 241,731 teacher tokens, 231,132 scored rows, 752.8 s)
| Phase | Seconds | Share |
|---|---:|---:|
| Teacher forward on the GPU (`mx.eval` of chunk logits) | 571.5 | 75.9% |
| First-chunk setup + dispatch per window (guards, cache, graph build) | 87.6 | 11.6% |
| Per-row projection into the 8K vocabulary (scatter, sort, eval) | 89.1 | 11.8% |
| Per-row host scalar reads | 0.6 | 0.1% |
| Echo scoring, tail, later-chunk dispatch | 3.9 | 0.5% |
| Unattributed | 0.2 | 0.02% |

- Overall 321 tok/s with the probe's own projection work (the earlier untimed run: 782 s, 309 tok/s, so the timers cost nothing measurable). Forward only (eval + dispatch) 367 tok/s; projection removed entirely 365 tok/s.
- Process CPU during the forward eval was 12.7% of its wall time, so the forward is GPU/memory bound, not CPU-orchestration bound (the 32-window sentinel had shown 54%, but it was a cold run).
- Mean time per forward chunk: 0.121 s at 29 tokens, 0.310 s at 98, 0.488 s at 211 (dispatch adds 18, 41, 75 ms). The first-chunk dispatch grows with tokens, so it is mostly graph building, not fixed guard overhead.
- Parity: the aggregates equal the earlier untimed full run to 2.1e-7 absolute (150 numbers, same keys), so the projection-mass result and k = 32 stand. The real-engine runs are not bit-identical to each other: two timers-off sentinels differ by up to 4.2e-7, timers-on vs off by 3.6e-7. My packet said "must equal"; the honest criterion met is "within run-to-run float noise".
- Cold vs warm: the same 32-window sentinel took 23.2 s, then 18.3 s (timers off, back to back), 22.5 s timers on, so a single timing carries about 20% noise.

## What it means (ANALYTIC, from the numbers above)
- Batching windows cannot reach the 2.0x gate: fitting time per chunk against tokens gives a fixed part of about 0.06-0.13 s against 0.31-0.49 s for typical chunks, i.e. 13-26% of the forward. Amortising all of it would give 1.15-1.35x on the forward at best. The global fit has r2 = 0.69, below my 0.8 rule, so treat the range as indicative. Recommendation: do not build batched prefill for this teacher.
- Projection share is 11.9%, which falls in a gap my pre-registered rule left open (it said at least 25% means act, under 10% means ignore). Even a free projection would give 1.14x. The batched projection candidate stays unadmitted and is only worth bundling with the teacher-cache writer.
- Teacher time for the frozen 50M-token distillation test, using t64-training's own conversion (37 h at 309 tok/s): about 35.6 h at 321 tok/s, about 31 h at 365 tok/s. So the Mac route cannot finish the frozen test overnight, and no software lever found here changes that by more than about 15%.
- Options for t64-training and the owner (their decision; I recommend the second): (1) run the frozen 50M test anyway (about 31-36 h of exclusive Mac Qwen time); (2) register a smaller pilot, for example 10M student tokens (about 6-7 h), to get a first measured distillation-quality signal while the 3B pair runs finish; (3) move the teacher to a WRX 4090 after the seed-1997 MoE run ends (~8:30 PM), which needs a fit check for the teacher on 24 GB.
