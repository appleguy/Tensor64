# Tick pinned-checkpoint predictions

Evidence labels are kept separate: MEASURED-PHYS calibrates constants, FLOOR is a transfer lower bound, and SIM-TICK is an extrapolated event schedule.

## MEASURED-PHYS calibration
- D640 PI: MEASURED-PHYS b-ecz.3; physical PI 2.4078 ticks/B at 46.875 MHz; run_fast_round_poll_out + run_resident_lba8500000; rate 19.467979 MB/s.
- D640 residency: MEASURED-PHYS b-ecz.3; ROM f2a408f2 1118.62 ms vs residency build 1072.22 ms; PI bytes 14,757,760 -> 13,829,760; delta 928,000 B / 46.40 ms; per-byte FLOOR 47.7 ms.
- D640 raw PI FLOOR: 14,757,760 B = 758.1 ms at the physical ticks/B rate.
- Falcon unit counters: MEASURED-PHYS benchmarks/n64/hardware_telemetry.c; physical-sc64/20261005-143948--0700-falcon-h1-24tok-bitexact-stage8/telemetry.txt; 46.875 MHz; Falcon ROM 51,243,040 B/token.
- Physical unit prices: Mamba2 prep/scan/gate 8.61/2.10/3.13 ms/layer; scan 1.999 ticks/state-element.
- Physical attention slopes (all 24 Falcon layers): rope=0.001 ms/context, dots=2.821 ms/context, softmax=0.533 ms/context, reduce=3.233 ms/context; residual other=30.88 ms/layer.

## SIM-TICK predictions
| Model | Context | PI floor ms | Mamba ms | Attention ms | MLP/norm/other ms | Vocab/head ms | Serialized total ms | KV cache B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tiiuae/Falcon-H1-Tiny-90M-Instruct | 64 | 2632.2 | 332.2 | 764.0 | 741.1 | 841.9 | 5311.3 | 786,432 |
| tiiuae/Falcon-H1-Tiny-90M-Instruct | 256 | 2632.2 | 332.2 | 2028.8 | 741.1 | 841.9 | 6576.1 | 3,145,728 |
| PleIAs/Monad | 64 | 1466.5 | 0.0 | 1850.3 | 988.1 | 105.2 | 4410.1 | 4,194,304 |
| PleIAs/Monad | 256 | 1466.5 | 0.0 | 6019.5 | 988.1 | 105.2 | 8579.3 | 16,777,216 |

### tiiuae/Falcon-H1-Tiny-90M-Instruct context 64 per-unit timeline
- weight_PI [FLOOR]: 0.0–2632.2 ms (2632.2 ms); 51,243,040 B; MEASURED-PHYS b-ecz.3; physical PI 2.4078 ticks/B at 46.875 MHz; run_fast_round_poll_out + run_resident_lba8500000.
- Mamba2_prep [MEASURED-PHYS]: 2632.2–2838.9 ms (206.7 ms); MEASURED-PHYS aggregate/24 layers.
- Mamba2_scan [MEASURED-PHYS]: 2838.9–2889.2 ms (50.3 ms); MEASURED-PHYS aggregate/24 layers.
- Mamba2_gate [MEASURED-PHYS]: 2889.2–2964.4 ms (75.1 ms); MEASURED-PHYS aggregate/24 layers.
- attention_rope [SIM-TICK]: 2964.4–2969.9 ms (5.5 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_dots [SIM-TICK]: 2969.9–3149.8 ms (179.9 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_softmax [SIM-TICK]: 3149.8–3184.6 ms (34.8 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_reduce [SIM-TICK]: 3184.6–3392.5 ms (207.9 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_other [SIM-TICK]: 3392.5–3728.3 ms (335.9 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- MLP_norm_other [SIM-TICK]: 3728.3–4469.4 ms (741.1 ms); SIM-TICK shape-scaled Falcon non-Mamba/non-attention residual.
- vocab_head [MEASURED-PHYS]: 4469.4–5311.3 ms (841.9 ms); SIM-TICK vocab*hidden scaling of physical Falcon decode-head counter.
- Ranked optimizations (saved ms): 1. 2K vocabulary shortlist 789.3 (SIM-TICK; output-changing; compute-only saving, no PI bytes credited); 2. 6 MB weight residency 308.2 (FLOOR; requires 6 MB budget after runtime buffers); 3. INT8 KV cache 104.0 (SIM-TICK; assumes attention reduce time is KV-byte-linear; accuracy unmeasured); 4. attention/MLP fusion 0.0 (SIM-TICK; no physical fused event or transferable cost; zero credited)

### tiiuae/Falcon-H1-Tiny-90M-Instruct context 256 per-unit timeline
- weight_PI [FLOOR]: 0.0–2632.2 ms (2632.2 ms); 51,243,040 B; MEASURED-PHYS b-ecz.3; physical PI 2.4078 ticks/B at 46.875 MHz; run_fast_round_poll_out + run_resident_lba8500000.
- Mamba2_prep [MEASURED-PHYS]: 2632.2–2838.9 ms (206.7 ms); MEASURED-PHYS aggregate/24 layers.
- Mamba2_scan [MEASURED-PHYS]: 2838.9–2889.2 ms (50.3 ms); MEASURED-PHYS aggregate/24 layers.
- Mamba2_gate [MEASURED-PHYS]: 2889.2–2964.4 ms (75.1 ms); MEASURED-PHYS aggregate/24 layers.
- attention_rope [SIM-TICK]: 2964.4–2970.1 ms (5.8 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_dots [SIM-TICK]: 2970.1–3691.7 ms (721.5 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_softmax [SIM-TICK]: 3691.7–3828.7 ms (137.0 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_reduce [SIM-TICK]: 3828.7–4657.3 ms (828.6 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_other [SIM-TICK]: 4657.3–4993.2 ms (335.9 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- MLP_norm_other [SIM-TICK]: 4993.2–5734.2 ms (741.1 ms); SIM-TICK shape-scaled Falcon non-Mamba/non-attention residual.
- vocab_head [MEASURED-PHYS]: 5734.2–6576.1 ms (841.9 ms); SIM-TICK vocab*hidden scaling of physical Falcon decode-head counter.
- Ranked optimizations (saved ms): 1. 2K vocabulary shortlist 789.3 (SIM-TICK; output-changing; compute-only saving, no PI bytes credited); 2. INT8 KV cache 414.3 (SIM-TICK; assumes attention reduce time is KV-byte-linear; accuracy unmeasured); 3. 6 MB weight residency 308.2 (FLOOR; requires 6 MB budget after runtime buffers); 4. attention/MLP fusion 0.0 (SIM-TICK; no physical fused event or transferable cost; zero credited)

### PleIAs/Monad context 64 per-unit timeline
- weight_PI [FLOOR]: 0.0–1466.5 ms (1466.5 ms); 28,549,377 B; MEASURED-PHYS b-ecz.3; physical PI 2.4078 ticks/B at 46.875 MHz; run_fast_round_poll_out + run_resident_lba8500000.
- attention_rope [SIM-TICK]: 1466.5–1473.9 ms (7.4 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_dots [SIM-TICK]: 1473.9–1713.8 ms (239.9 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_softmax [SIM-TICK]: 1713.8–1760.1 ms (46.3 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_reduce [SIM-TICK]: 1760.1–2868.9 ms (1108.8 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_other [SIM-TICK]: 2868.9–3316.7 ms (447.8 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- MLP_norm_other [SIM-TICK]: 3316.7–4304.9 ms (988.1 ms); SIM-TICK shape-scaled Falcon non-Mamba/non-attention residual.
- vocab_head [SIM-TICK]: 4304.9–4410.1 ms (105.2 ms); SIM-TICK vocab*hidden scaling of physical Falcon decode-head counter.
- Ranked optimizations (saved ms): 1. INT8 KV cache 554.4 (SIM-TICK; assumes attention reduce time is KV-byte-linear; accuracy unmeasured); 2. 6 MB weight residency 308.2 (FLOOR; requires 6 MB budget after runtime buffers); 3. 2K vocabulary shortlist 78.9 (SIM-TICK; output-changing; compute-only saving, no PI bytes credited); 4. attention/MLP fusion 0.0 (SIM-TICK; no physical fused event or transferable cost; zero credited)

### PleIAs/Monad context 256 per-unit timeline
- weight_PI [FLOOR]: 0.0–1466.5 ms (1466.5 ms); 28,549,377 B; MEASURED-PHYS b-ecz.3; physical PI 2.4078 ticks/B at 46.875 MHz; run_fast_round_poll_out + run_resident_lba8500000.
- attention_rope [SIM-TICK]: 1466.5–1474.2 ms (7.7 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_dots [SIM-TICK]: 1474.2–2436.2 ms (962.0 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_softmax [SIM-TICK]: 2436.2–2618.9 ms (182.7 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_reduce [SIM-TICK]: 2618.9–7038.2 ms (4419.3 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- attention_other [SIM-TICK]: 7038.2–7486.0 ms (447.8 ms); SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes.
- MLP_norm_other [SIM-TICK]: 7486.0–8474.1 ms (988.1 ms); SIM-TICK shape-scaled Falcon non-Mamba/non-attention residual.
- vocab_head [SIM-TICK]: 8474.1–8579.3 ms (105.2 ms); SIM-TICK vocab*hidden scaling of physical Falcon decode-head counter.
- Ranked optimizations (saved ms): 1. INT8 KV cache 2209.6 (SIM-TICK; assumes attention reduce time is KV-byte-linear; accuracy unmeasured); 2. 6 MB weight residency 308.2 (FLOOR; requires 6 MB budget after runtime buffers); 3. 2K vocabulary shortlist 78.9 (SIM-TICK; output-changing; compute-only saving, no PI bytes credited); 4. attention/MLP fusion 0.0 (SIM-TICK; no physical fused event or transferable cost; zero credited)

## FLOOR held-out check
- PI-only floor: 9.522 s vs ~10.000 s reference; error -4.78%.

## SIM-TICK held-out check
- Full serialized Tick estimate: 11.851 s vs ~10.000 s reference; error +18.51% (+1851 ms).
- Non-PI unit baseline: 2328.5 ms from Falcon n=1 physical context 15; old held-out context is ~2 and was not used for a correction. Source: docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md:12.

## SIM-TICK limits
- MLP/norm/other is an aggregate physical Falcon residual scaled by layers×hidden×intermediate, not an isolated MLP measurement.
- Monad Llama attention, BF16 KV, INT4 weights and unit-cost transfer are extrapolations; no Monad physical capture exists.
- Input embedding lookup is not priced. KV cache bytes are explicit; KV read time is priced through the Falcon reduce-counter slope.
- Residency assumes 6,000,000 streamed weight bytes remain resident; output shortlist is model-changing; fusion receives 0 ms without a physical fused measurement.
- Context slope is fit only to Falcon positions 15 and 34 and extrapolated to 64/256.
