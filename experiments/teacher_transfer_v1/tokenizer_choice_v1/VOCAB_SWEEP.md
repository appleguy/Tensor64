# Student vocabulary sweep: BPE efficiency and N64 placement

## Fit and held-out results

Reused `build_teacher_written_tokenizers.py`, `fit_v3.jsonl`, the matched 1,593-record seed files, the same 15% `source_family` fold (1,364 train / 229 held out), NFKD-to-ASCII normalization, P1 controls 0–8, ByteLevel pretokenization, and `min_frequency=2`. Fitted both `qwen-mix` and `nemo-mix` at 24,576, 32,768 and 49,152; mix is fit_v3 plus the teacher's train-split answers. The 24k rows reproduce the prior table exactly.

| Tokenizer | Vocab | tok/char reviewed | tok/answer reviewed | tok/char Qwen-written | tok/answer Qwen | tok/char Nemo-written | tok/answer Nemo | prompt mean / p95 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P16 control | 16,384 | 0.2150 | 38.42 | 0.2102 | 38.49 | 0.2057 | 36.12 | 19.7 / 28 / 28 |
| qwen-mix | 16,384 | 0.2135 | 38.14 | 0.2086 | 38.19 | 0.2029 | 35.64 | 20.2 / 29 / 31 |
| nemo-mix | 16,384 | 0.2133 | 38.12 | 0.2085 | 38.17 | 0.2028 | 35.62 | 20.2 / 29 / 31 |
| qwen-mix | 24,576 | 0.2045 | 36.53 | 0.1997 | 36.57 | 0.1938 | 34.03 | 19.7 / 29 / 30 |
| nemo-mix | 24,576 | 0.2045 | 36.53 | 0.1997 | 36.57 | 0.1938 | 34.03 | 19.7 / 29 / 30 |
| qwen-mix | 32,768 | 0.2003 | 35.79 | 0.1952 | 35.73 | 0.1896 | 33.30 | 19.2 / 28 / 29 |
| nemo-mix | 32,768 | 0.2003 | 35.79 | 0.1952 | 35.73 | 0.1897 | 33.31 | 19.2 / 28 / 29 |
| qwen-mix | 49,152 | 0.1950 | 34.84 | 0.1902 | 34.83 | 0.1842 | 32.35 | 18.8 / 28 / 28 |
| nemo-mix | 49,152 | 0.1951 | 34.86 | 0.1903 | 34.84 | 0.1843 | 32.38 | 18.8 / 28 / 28 |

Reviewed tok/char improves 4.9%, 6.8% and 9.3% at 24k/32k/48k vs P16. Qwen/Nemo mix fits remain nearly indistinguishable; this is a vocab-size effect, not evidence for teacher-specific tokenization quality.

## Placement and per-token cost

Used the real tokenizer JSON table inventory and `codesign/rdram_placer/optimize.py:solve` with `n64_cost_rows.py` ABI sizes. `cart_rom` is the SC64 SDRAM tier. Requested placement: embedding rows and merge/offset/pool/byte-ID tables in SC64 SDRAM; rank-128 head A/B and float32 logits in RDRAM. Each decode token reads one 272-byte embedding row over PI (272 B/token versus a fully resident row; 0 additional B/token versus 16k because row width is unchanged).

| Vocab | Tokenizer tables B | Embeddings + tables in SC64 SDRAM B | Head A+B in RDRAM B | Full RDRAM required B | Head matmul ms | Tick whole decoder ms/token | PI B/token (additional vs 16k; ms/token) | Net ms saved/char |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 295,725–296,042 | 4,752,173–4,752,490 | 1,089,792 | 8,673,016 | 20.875 | 827.127 | 272 (+0; 0.0152) | P16 0; 16k mix +1.24 to +1.41 |
| 24,576 | 451,656–451,677 | 7,136,328–7,136,349 | 1,618,176 | 9,234,168 | 30.996 | 841.146 | 272 (+0; 0.0152) | +5.82 |
| 32,768 | 608,941–608,970 | 9,521,837–9,521,866 | 2,146,560 | 9,795,320 | 41.118 | 855.123 | 272 (+0; 0.0152) | +6.55 |
| 49,152 | 925,336–925,420 | 14,294,680–14,294,764 | 3,203,328 | 10,917,624 | 61.360 | 883.036 | 272 (+0; 0.0152) | +5.55 to +5.64 |

`Full RDRAM required` includes 7,517,688 B of current-profile core, 4V logits and head A+B. The current strict policy is 7,597,480 B; physical RDRAM is 8,388,608 B. The deterministic forced-tier solver places each asset-only split, but proves the complete requested placement infeasible at both limits, including P16. The current feasible P16 placement leaves the head on SC64 SDRAM: existing placer estimate is 55.98 ms/token for head A+B PI service (56.00 ms/token including other serialized PI objects). Moving the head to RDRAM is therefore not a usable placement without first changing the memory plan.

The one-row PI estimate is the PI-v2 law applied to 272 B; the fitted law starts at 512 B, so 0.0152 ms is an extrapolation. Head matmul is the existing rank-128 analytic/Tick proxy, `40.4851 ms × [128×(512+V)] / [8192×512]`; it includes A+B GEMVs, not output unpack or argmax. Whole-token values come from `vocab_whatif.py` / `headrank_english_sweep_20261103.py` (G5/R2/F1344, PI-fast, `p5_sd8_hold_steady`), extrapolated from the 8k e2e calibration; physical head-ratio probes cover only through 16k. This whole-token Tick profile is separate from the current champion high-water profile above: its own projected RDRAM is 6,431,136 / 6,959,520 / 7,487,904 / 8,544,672 B at 16k/24k/32k/48k, so 48k also exceeds strict RDRAM there.

## Net screen

Use reviewed held-out tok/char. Baseline is P16 at 0.215 tok/char and 827.127 ms/token; add the same 0.0152 ms one-row PI service to baseline and candidates. Score `P16 tok/char × P16 ms/token − candidate tok/char × candidate ms/token`. Equivalently, fewer-token savings minus the candidate's added whole-decoder per-token Tick cost. The mix-16k alternatives score +1.24/+1.41 ms/character against P16; 24k scores +5.82, 32k +6.55 and 48k +5.55 to +5.64. **32k is the conditional net winner.** This is a latency/tokenization screen only, not student quality evidence; no GPU pretrain or physical N64/SC64 measurement was run. The current full-profile head-in-RDRAM placement fails, so retain P16 pending a memory-plan change and later quality pretrain.

Reproducibility, tokenizer hashes, complete metric/cost rows, formulas and the exact two layout profiles are in `VOCAB_SWEEP.json`.
