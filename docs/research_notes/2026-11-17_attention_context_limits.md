# Attention cost and memory vs context length: Monad and Falcon-H1 on the N64 (2026-11-17, b-5fbif.1)

Generator: `PYTHONPATH=. /Volumes/NVM/AI_Agent_Runtime/venvs/t64-event-sim/bin/python -m codesign.event_sim.attention_context_limits --json codesign/event_sim/attention_context_limits.json --md out.md`. Inputs: `checkpoint_tick.predict` (SIM-TICK), `checkpoint_geometries.json`, PI 2.4078 ticks/B (MEASURED-PHYS). No attention-mechanism change.

Labels: `*` = SIM-TICK extrapolation. Tick's attention slope is fit only to Falcon physical ctx 15/34; every ctx here (32-256) and every Monad number is extrapolated (no Monad physical capture). KV format scales only the attention `reduce` term by bytes/element (baseline 2 B); INT8/Q15 dequant cost is NOT priced. FP16 and Q15 are both 2 B so they price identically (differ only in quality). Spilled KV is priced as a per-token PI FLOOR read (all spilled bytes read once per token).

ASSUMPTIONS (not measured): RDRAM 8 MiB; KV(+Mamba state) budget 3 MiB when weights stream via PI, 1 MiB when the 6 MB weight-residency optimization is on. Falcon Mamba state (24 layers x 24x32x64 = 1,179,648 elems) is fixed-size, 2.25 MiB at int16 (4.5 MiB at FP32), independent of context, and is counted against the budget.

PC quality: ctx-64 cells are **MEASURED-PC (not console)** from `benchmarks/n64/kv_agreement/run_kv_agreement.py` (24 prompts, 32-token system prompt, thinking off, greedy 32 tokens; free = free-run token agreement, tf = teacher-forced top-1 vs FP32 full-context, dLogit = max abs logit delta); other ctx rows were not run. The ctx-64 FP32 row is the window-64 eviction effect alone, so format cost = difference from it. Previously every cell was a placeholder. No KV-only token-agreement run exists (`codesign/two_position_host/numerics/EXISTING_KV_QAT_RESULT.md` is a bundled weight+KV logit diff). Command a PC lane would run per model/ctx/format (script to be written):
`python -m codesign.numerics_v1.kv_agreement --model <model_id> --ctx <32|48|64|128|256> --kv <FP32|FP16|Q15|INT8>` -> greedy token agreement % vs full-context FP32 KV, using `codesign/numerics_v1/shared_qat.py` `kv_ste` (per-64-element head INT8) as the fake-quant reference.

## Tables

### PleIAs/Monad

KV elements/position 32,768; Mamba state elements 0.

| ctx | KV fmt | KV MiB | +Mamba state MiB | fits 3 MiB budget (streamed weights) | decode ms/tok (streamed) | fits 1 MiB (6 MB resident) | decode ms/tok (resident6MB) | PC quality |
|---:|---|---:|---:|---|---:|---|---:|---|
| 32 | FP32 | 4.00 | 0.00 | spill 1.00 MiB to SDRAM | 4326.1* | spill 3.00 MiB to SDRAM | 4433.9* | not run (ctx 64 only) |
| 32 | FP16 | 2.00 | 0.00 | RDRAM | 3715.2* | spill 1.00 MiB to SDRAM | 3769.1* | not run (ctx 64 only) |
| 32 | Q15 | 2.00 | 0.00 | RDRAM | 3715.2* | spill 1.00 MiB to SDRAM | 3769.1* | not run (ctx 64 only) |
| 32 | INT8 | 1.00 | 0.00 | RDRAM | 3436.7* | RDRAM | 3436.7* | not run (ctx 64 only) |
| 48 | FP32 | 6.00 | 0.00 | spill 3.00 MiB to SDRAM | 5057.2* | spill 5.00 MiB to SDRAM | 5164.9* | not run (ctx 64 only) |
| 48 | FP16 | 3.00 | 0.00 | RDRAM | 4062.7* | spill 2.00 MiB to SDRAM | 4170.4* | not run (ctx 64 only) |
| 48 | Q15 | 3.00 | 0.00 | RDRAM | 4062.7* | spill 2.00 MiB to SDRAM | 4170.4* | not run (ctx 64 only) |
| 48 | INT8 | 1.50 | 0.00 | RDRAM | 3646.2* | spill 0.50 MiB to SDRAM | 3673.1* | not run (ctx 64 only) |
| 64 | FP32 | 8.00 | 0.00 | spill 5.00 MiB to SDRAM | 5788.2* | spill 7.00 MiB to SDRAM | 5895.9* | MEASURED-PC 44.66% free / 65.23% tf, max dLogit 35.2 |
| 64 | FP16 | 4.00 | 0.00 | spill 1.00 MiB to SDRAM | 4464.0* | spill 3.00 MiB to SDRAM | 4571.7* | MEASURED-PC 44.66% free / 65.23% tf, max dLogit 35.2 |
| 64 | Q15 | 4.00 | 0.00 | spill 1.00 MiB to SDRAM | 4464.0* | spill 3.00 MiB to SDRAM | 4571.7* | MEASURED-PC 8.72% free / 15.36% tf, max dLogit 38.4 |
| 64 | INT8 | 2.00 | 0.00 | RDRAM | 3855.7* | spill 1.00 MiB to SDRAM | 3909.5* | MEASURED-PC 44.66% free / 65.23% tf, max dLogit 35.1 |
| 128 | FP32 | 16.00 | 0.00 | spill 13.00 MiB to SDRAM | 8712.3* | spill 15.00 MiB to SDRAM | 8820.1* | not run (ctx 64 only) |
| 128 | FP16 | 8.00 | 0.00 | spill 5.00 MiB to SDRAM | 6069.2* | spill 7.00 MiB to SDRAM | 6176.9* | not run (ctx 64 only) |
| 128 | Q15 | 8.00 | 0.00 | spill 5.00 MiB to SDRAM | 6069.2* | spill 7.00 MiB to SDRAM | 6176.9* | not run (ctx 64 only) |
| 128 | INT8 | 4.00 | 0.00 | spill 1.00 MiB to SDRAM | 4747.6* | spill 3.00 MiB to SDRAM | 4855.3* | not run (ctx 64 only) |
| 256 | FP32 | 32.00 | 0.00 | spill 29.00 MiB to SDRAM | 14560.6* | spill 31.00 MiB to SDRAM | 14668.3* | not run (ctx 64 only) |
| 256 | FP16 | 16.00 | 0.00 | spill 13.00 MiB to SDRAM | 9279.5* | spill 15.00 MiB to SDRAM | 9387.3* | not run (ctx 64 only) |
| 256 | Q15 | 16.00 | 0.00 | spill 13.00 MiB to SDRAM | 9279.5* | spill 15.00 MiB to SDRAM | 9387.3* | not run (ctx 64 only) |
| 256 | INT8 | 8.00 | 0.00 | spill 5.00 MiB to SDRAM | 6639.0* | spill 7.00 MiB to SDRAM | 6746.8* | not run (ctx 64 only) |

Prefill vs decode (PleIAs/Monad, FP16 KV, token-serial prefill; system prompt 32 tokens):

| prompt tokens | prefill s* | decode ms/tok at ctx* | sys-prompt prefill s* | sys-prompt KV FP16 B | cart DMA ms (FLOOR) | saved s* |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 108.1 | 3715.2 | 108.1 | 2,097,152 | 107.7 | 108.0 |
| 48 | 170.5 | 4062.7 | 108.1 | 2,097,152 | 107.7 | 108.0 |
| 64 | 238.5 | 4410.1 | 108.1 | 2,097,152 | 107.7 | 108.0 |
| 128 | 565.9 | 5799.8 | 108.1 | 2,097,152 | 107.7 | 108.0 |
| 256 | 1487.5 | 8579.3 | 108.1 | 2,097,152 | 107.7 | 108.0 |

### tiiuae/Falcon-H1-Tiny-90M-Instruct

KV elements/position 6,144; Mamba state elements 1,179,648.

| ctx | KV fmt | KV MiB | +Mamba state MiB | fits 3 MiB budget (streamed weights) | decode ms/tok (streamed) | fits 1 MiB (6 MB resident) | decode ms/tok (resident6MB) | PC quality |
|---:|---|---:|---:|---|---:|---|---:|---|
| 32 | FP32 | 0.75 | 4.50 | spill 0.75 MiB to SDRAM | 5245.4* | spill 0.75 MiB to SDRAM | 5245.4* | not run (ctx 64 only) |
| 32 | FP16 | 0.38 | 2.25 | RDRAM | 5100.5* | spill 0.38 MiB to SDRAM | 5120.7* | not run (ctx 64 only) |
| 32 | Q15 | 0.38 | 2.25 | RDRAM | 5100.5* | spill 0.38 MiB to SDRAM | 5120.7* | not run (ctx 64 only) |
| 32 | INT8 | 0.19 | 2.25 | RDRAM | 5048.3* | spill 0.19 MiB to SDRAM | 5058.4* | not run (ctx 64 only) |
| 48 | FP32 | 1.12 | 4.50 | spill 1.12 MiB to SDRAM | 5422.7* | spill 1.12 MiB to SDRAM | 5422.7* | not run (ctx 64 only) |
| 48 | FP16 | 0.56 | 2.25 | RDRAM | 5205.9* | spill 0.56 MiB to SDRAM | 5236.2* | not run (ctx 64 only) |
| 48 | Q15 | 0.56 | 2.25 | RDRAM | 5205.9* | spill 0.56 MiB to SDRAM | 5236.2* | not run (ctx 64 only) |
| 48 | INT8 | 0.28 | 2.25 | RDRAM | 5127.8* | spill 0.28 MiB to SDRAM | 5143.0* | not run (ctx 64 only) |
| 64 | FP32 | 1.50 | 4.50 | spill 1.50 MiB to SDRAM | 5600.0* | spill 1.50 MiB to SDRAM | 5600.0* | MEASURED-PC 87.11% free / 94.53% tf, max dLogit 34.5 |
| 64 | FP16 | 0.75 | 2.25 | RDRAM | 5311.3* | spill 0.75 MiB to SDRAM | 5351.7* | MEASURED-PC 87.11% free / 94.53% tf, max dLogit 34.5 |
| 64 | Q15 | 0.75 | 2.25 | RDRAM | 5311.3* | spill 0.75 MiB to SDRAM | 5351.7* | MEASURED-PC 1.3% free / 51.82% tf, max dLogit 47.6 |
| 64 | INT8 | 0.38 | 2.25 | RDRAM | 5207.4* | spill 0.38 MiB to SDRAM | 5227.6* | MEASURED-PC 57.81% free / 92.58% tf, max dLogit 35.5 |
| 128 | FP32 | 3.00 | 4.50 | spill 3.00 MiB to SDRAM | 6309.3* | spill 3.00 MiB to SDRAM | 6309.3* | not run (ctx 64 only) |
| 128 | FP16 | 1.50 | 2.25 | spill 0.75 MiB to SDRAM | 5773.3* | spill 1.50 MiB to SDRAM | 5813.7* | not run (ctx 64 only) |
| 128 | Q15 | 1.50 | 2.25 | spill 0.75 MiB to SDRAM | 5773.3* | spill 1.50 MiB to SDRAM | 5813.7* | not run (ctx 64 only) |
| 128 | INT8 | 0.75 | 2.25 | RDRAM | 5525.5* | spill 0.75 MiB to SDRAM | 5565.9* | not run (ctx 64 only) |
| 256 | FP32 | 6.00 | 4.50 | spill 6.00 MiB to SDRAM | 7727.9* | spill 6.00 MiB to SDRAM | 7727.9* | not run (ctx 64 only) |
| 256 | FP16 | 3.00 | 2.25 | spill 2.25 MiB to SDRAM | 6697.3* | spill 3.00 MiB to SDRAM | 6737.7* | not run (ctx 64 only) |
| 256 | Q15 | 3.00 | 2.25 | spill 2.25 MiB to SDRAM | 6697.3* | spill 3.00 MiB to SDRAM | 6737.7* | not run (ctx 64 only) |
| 256 | INT8 | 1.50 | 2.25 | spill 0.75 MiB to SDRAM | 6202.2* | spill 1.50 MiB to SDRAM | 6242.6* | not run (ctx 64 only) |

Prefill vs decode (tiiuae/Falcon-H1-Tiny-90M-Instruct, FP16 KV, token-serial prefill; system prompt 32 tokens):

| prompt tokens | prefill s* | decode ms/tok at ctx* | sys-prompt prefill s* | sys-prompt KV FP16 B | cart DMA ms (FLOOR) | saved s* |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 159.9 | 5100.5 | 159.9 | 393,216 | 20.2 | 159.9 |
| 48 | 242.5 | 5205.9 | 159.9 | 393,216 | 20.2 | 159.9 |
| 64 | 326.6 | 5311.3 | 159.9 | 393,216 | 20.2 | 159.9 |
| 128 | 680.3 | 5732.9 | 159.9 | 393,216 | 20.2 | 159.9 |
| 256 | 1468.5 | 6576.1 | 159.9 | 393,216 | 20.2 | 159.9 |

## Findings
- Decode is weight-PI bound: ~3.7 s (Monad) / ~5.1 s (Falcon) per token at ctx 32 is almost all streaming weights. Context only matters once KV is large: Monad ctx 256 FP16 adds ~+4.9 s (8.6 s total; 16 MiB KV, mostly spill); Falcon ctx 256 adds ~+1.5 s.
- Monad KV is 64 KiB/position FP16 (64 layers x 4 heads x 64 x K,V): 4 MiB at ctx 64, 16 MiB at 256 -> spills to SC64 SDRAM beyond ~ctx 48 (FP16) / ctx 96 (INT8) under the 3 MiB budget. Falcon KV is 12 KiB/position (2 KV heads), but its fixed 2.25 MiB Mamba state leaves little room.
- Prefill is token-serial (no batching; each prompt token re-streams all weights): ~108 s (Monad) / ~160 s (Falcon) for a 32-token system prompt, and ~4-5 min for 64 tokens. This dwarfs decode.
- Offline system-prompt KV on the cartridge (32 tokens, FP16): Monad 2 MiB, Falcon 384 KiB (+ Falcon Mamba state snapshot 2.25 MiB, not in the table; add ~110 ms PI). Loading at the PI FLOOR costs ~108 ms / ~20 ms vs 108 s / 160 s prefill: saves ~all prompt prefill, quality-neutral (same math, precomputed). Needs fixed chat template and prompt; user turn prefill remains.
- Short prompts and a minimal chat template are the biggest lever: each prompt token costs a full token time (~3.5-5 s).

## Recommendation (MEASURED-PC, ctx 64)
- Context length 64 for both models stays (32-token cartridge system prompt + ~32 user/reply tokens). Agreement vs FP32 full-context is limited mainly by the window-64 eviction (Monad 44.7% free / 65.2% tf; Falcon 87.1% / 94.5%), not by KV format.
- Monad: INT8 KV CONFIRMED (identical to FP16 and to FP32-window: 44.66% free / 65.23% tf; 2 MiB, fits RDRAM). FP16 is the fallback.
- Falcon-H1: FP16 KV CONFIRMED over INT8 (FP16 = FP32-window 87.1% / 94.5%; INT8 drops to 57.8% free / 92.6% tf, 3 of 24 prompts identical vs 5). Do not use INT8 for Falcon.
- Q15 KV REJECTED as specified (unscaled int16, range [-1,1)): Monad 32% of values clip (peak |kv| 17.2), 8.7% / 15.4%; Falcon 1.3% free / 51.8% tf. Use FP16 instead at the same bytes, or add a per-head scale.
- Store the system-prompt KV (and Falcon state snapshot) on the cartridge ROM and DMA it at boot.
