# Quant sweep: Monad 57M and Falcon-H1-Tiny-90M-Instruct (host CPU, weight-only fake-quant)

Lane t64-quant-sweep (b-17tn6, b-vawy3, b-3t3gn, b-xa92f -> b-5fbif.11). Code: `experiments/quant_sweep/quant_sweep.py`, table: `quant_sweep_table.py`, test: `tests/test_quant_sweep_scale_floor.py`.
Raw data (private): `/Volumes/NVM/Tensor64-Private/results/quant-sweep/g32/{monad,falcon,falcon_b,falcon_legacy}/`.

## Method
- Weight-only fake-quant of every `nn.Linear` (FP32 compute). Symmetric, group 32 along the input dim, one fp16 scale per group, codes in [-q-1, q], q = 2^(b-1)-1. Scale floored at 2^-14 (fp16 min normal) -- see the root cause below.
- Variants: W8, W6, W4 g32 "with exceptions" (RTN), W4 no-exception control, W4 + GPTQ (llmcompressor sequential). Embedding/head: RTN 8-bit g32 in the GPTQ path. Mamba conv/dt/A_log/D, norms: kept FP32.
- Metrics: held-out bpb, KL(FP32||variant), teacher-forced argmax agreement, greedy 128-token generation over 20 fixed prompts (position-wise matched tokens, first-divergence step), effective bpw (scales count 16 bits, unquantized tensors 16 bits).
- Deviations: Falcon n=100 held-out items (Monad n=200; Falcon without mamba_ssm kernels is ~40-50 min/variant); GPTQ calibration = 64 non-held-out panel391 items (not 128x512 fineweb); the generation set is the first 20 fixed95 prompts; Falcon W4 GPTQ/no-exc ran in a second process (`falcon_b`) and were merged.

## Monad 57M (200 held-out items)

| variant | bpb | d bpb % | KL to fp32 | tf argmax agree | greedy matched tok / 128 | first diverge step | bpw linear | bpw whole |
|---|---|---|---|---|---|---|---|---|
| fp32 | 1.2929 | +0.00% | - | - | - | - | - | 32.00 |
| w8 | 1.2936 | +0.06% | 0.0011 | 0.983 | 82.5 | 76.5 | 8.50 | 8.78 |
| w6 | 1.3052 | +0.95% | 0.0167 | 0.926 | 32.0 | 23.0 | 6.50 | 6.86 |
| w4 | 1.4608 | +12.99% | 0.3425 | 0.677 | 5.1 | 2.2 | 4.50 | 4.65 |
| w4_noexc | 1.5263 | +18.05% | 0.5381 | 0.604 | 5.0 | 1.6 | 4.50 | 4.50 |
| w4_gptq | 1.3551 | +4.81% | 0.1453 | 0.796 | 10.5 | 6.2 | 4.50 | 4.65 |

## Falcon-H1-Tiny-90M-Instruct (100 held-out items)

| variant | bpb | d bpb % | KL to fp32 | tf argmax agree | greedy matched tok / 128 | first diverge step | bpw linear | bpw whole |
|---|---|---|---|---|---|---|---|---|
| fp32 | 1.7866 | +0.00% | - | - | - | - | - | 32.00 |
| w8 | 1.7809 | -0.32% | 0.0022 | 0.972 | 42.3 | 35.6 | 8.50 | 9.89 |
| w6 | 1.7770 | -0.54% | 0.0354 | 0.907 | 19.2 | 17.2 | 6.50 | 8.26 |
| w4 | 1.9526 | +9.29% | 0.7435 | 0.614 | 5.5 | 2.8 | 4.50 | 5.25 |
| w4_gptq | 1.9054 | +6.65% | 0.4072 | 0.705 | 7.0 | 4.9 | 4.50 | 5.25 |
| w4_noexc | 2.3813 | +33.29% | 1.4045 | 0.468 | 3.0 | 1.8 | 4.50 | 4.50 |

Legacy per-row / g64 specs (re-run after the scale fix; linears only, RTN):

| variant | bpb | d bpb % | KL to fp32 | tf argmax agree | greedy matched tok / 128 | first diverge step | bpw linear | bpw whole |
|---|---|---|---|---|---|---|---|---|
| fp32 | 1.7866 | +0.00% | - | - | - | - | - | 32.00 |
| int8_pc | 1.7823 | -0.24% | 0.0070 | 0.956 | 31.4 | 26.8 | 8.03 | 9.51 |
| int4_g64 | 2.1605 | +20.93% | 0.9803 | 0.562 | 5.6 | 3.0 | 4.25 | 6.43 |

## Decoded samples (first fixed95 prompt, greedy)

### Monad

- `fp32`: 'No.\n\n### 5. Verification\n\nCross-check: Nintendo 64 = 64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×'
- `w8`: 'No.\n\n### 5. Verification\n\nCross-check: Nintendo 64 = 64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×64×'
- `w6`: 'Yes.\n\n### 5. Verification\n\nCross-check: Nintendo 64 = 64×32 = 1936 games\nBut user asks about "optical discs" specifically.\n\n∴ Answer: Yes, Nintendo 64 uses optical discs.\n\n### 6. Final Answer\n\nNintendo 64 uses optical di'
- `w4`: 'Yes, but with caveats.\n\n### 4. Technical Verification\n\n⟨H≈0.8⟩ The Nintter\'s cipher: "I\'m not the right way to write the game, but I\'m the right way to write it." The cartridge = the physical reality of the game, the cip'
- `w4_noexc`: "Yes, but with caveats.\n\n### 4. Technical Verification\n\n⟨H≈0.8⟩ \n*The cartridge-based system, like a gamble with the gamble's gamble, the cartridge-in-disc, the cartridge-in-disc-disc-disc-disc-disc-disc-disc-disc-disc-di"
- `w4_gptq`: 'No. The original 64 is the primary source of Nintendo\'s gameplay.\n\n### 4. Verification\n\nOption D: "Nintendo 64 is the primary source of Nintendoinning"\n\nThis directly contradicts the question\'s premise. The question asks'

### Falcon

- `fp32`: 'The question of whether the original Nintendo 64 (N64) loads games from optical discs or cartridges is a complex one that involves considerations of storage, compatibility, and the specific needs of the game system. Here'
- `w8`: 'The question of whether the original Nintendo 64 (N64) loads games from optical discs or cartridges is a complex one that depends on several factors, including the specific hardware configuration, the nature of the games'
- `w6`: "The question of whether the original Nintendo 64 (N64) loads games from optical discs or cartridges is a complex one that involves considerations of storage, compatibility, and the specific hardware used. Here's a breakd"
- `w4`: "Yes, the original Nintendo 64 does not directly support optical disc games. The key difference between the 64 and 64 platforms lies in the way these games are stored and played. Here's a detailed look:\n\n### 64: **Optical"
- `w4_gptq`: "The question of whether the original Nintendo 64 (Nintaku) loaded games from optical discs or cartridges is a matter of historical and technological significance, is complex and multifaceted. Here's a breakdown of the ke"
- `w4_noexc`: 'Yes, the original Nint 6-powered (N5) games, which include optical (ram) and optical (cathion) games, were not based on the traditional mechanical (ram) or mechanical (cathion) components found in original optical discs,'

### Falcon legacy

- `fp32`: 'The question of whether the original Nintendo 64 (N64) loads games from optical discs or cartridges is a complex one that involves considerations of storage, compatibility, and the specific needs of the game system. Here'
- `int8_pc`: "The question of whether the original Nintendo 64 (N64) loads games from optical discs or cartridges is a complex one that involves considerations of storage, compatibility, and user experience. Here's a breakdown of the "
- `int4_g64`: 'The question of whether the original Nintendo 64 games were stored on optical (photographically) optical discs or cartrays has been a subject of much debate among game developers and collectors. Here are a few points to '

## Root cause of the Falcon int8_pc / int4_g64 NaN
`(absmax/q).clamp_min(1e-12).half()`: 1e-12 is below the fp16 min normal/subnormal range (~6e-8), so the scale becomes 0. Rows with absmax ~1e-16..1e-37 (`model.layers.11.mamba.in_proj` rows 476, 1244; `model.layers.22.mamba.in_proj` rows 99, 867) then give 0/0 = NaN on exact-zero entries and inf->0 on the rest. NaN logits -> argmax 0 = `<|pad|>`. Fix: floor the scale at 2^-14 before `.half()` (`gq`). Keeping Mamba state parameters in FP32 was already the case and was not the cause. Test: `tests/test_quant_sweep_scale_floor.py` (old formula NaN, new finite and accurate).

## PC study (b-5fbif.11): Falcon int8 per-row `<|pad|>` output
Re-run (fixed scale, `gq(w, 8, 0)` on every `nn.Linear`, same prompts/chat template/greedy/36-new-token cap as `pc_study.py`; first 8 of the 30 Falcon prompts only, because the host was heavily loaded; script `/Volumes/NVM/AI_Agent_Runtime/tmp/pcrerun/rerun.py`, output `rerun.json`): **the `<|pad|>` output is gone.** 0/8 outputs contain any `<|pad|>`; 3/8 are token-identical to FP32 and the rest are fluent and on-topic (e.g. 'The capital of France is Paris...'), diverging only after some tokens. The cause is the same scale-underflow NaN: the PC study's `q_int8_pc` used the same `clamp_min(1e-12).half()` formula. Not re-run for the other 22 prompts; the claim covers the 8 run.

## Recommendation
Rule: lowest-bit variant within 1% bpb of FP32 and mean token agreement >= 90% of W8's.
- W6 passes bpb (Monad +0.95%, Falcon -0.54%) but greedy matched tokens are only ~39% (Monad 32.0 vs 82.5) and ~45% (Falcon 19.2 vs 42.3) of W8's. Fails the agreement criterion.
- W4 variants fail bpb (GPTQ best: Monad +4.8%, Falcon +6.7%); exceptions matter (no-exc Falcon +33%).
- **Monad: W8 g32. Falcon-H1-Tiny-90M-Instruct: W8 g32.**
- First console quantization (Falcon-H1-Tiny-90M-Instruct): W8 g32 with fp16 group scales (8.50 bpw on linears).
- Caveat: Falcon int8_pc (per-row) is also usable (bpb -0.24%, tf agree 0.956) but lower agreement than g32 W8 (0.972; 31 vs 42 matched tokens), so g32 is preferred.
