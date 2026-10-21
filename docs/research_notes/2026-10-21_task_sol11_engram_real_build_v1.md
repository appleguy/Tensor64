# Task: SOL11 real Engram v2 compute in X5 v6 (build flag + host replay verifier) (2026-10-21 11:3x PDT)

From `t64-codesign`. Bounded code. Host only: build ROMs, run host tests; NEVER run anything that touches the SC64
(`scripts/run_*_physical.py`, `scripts/sc64_*`); I run the console. No GPU, no network.

## Why
SOL11 (ChatGPT, zd 8d94) froze predictions for the cost of the REAL Engram v2 per-token compute against the X5 v6 stand-in
(`docs/research_notes/manual_sol_20261020/sol11/sol11_frozen_predictions_v1.json`, sha in `.sha256`, NEVER edit). Contract:
`sol11/sol11_contract_v1.md` (read fully; where this file differs, this file wins). Reuse its tested helpers:
`sol11_fusion_pack.py` (fused K/V bytes), `sol11_row_contract.py` (row codec), `sol11_q6_oracle.c` (Q6 oracle).
Today the stand-in (`benchmarks/n64/heldout_x5_v6/x5v6_main.c:527-548`) decodes 8 rows, quantizes, runs ONE 512x512 INT4 GEMV
into scratch and discards it; its LBA hash is a Murmur2 stand-in (`x5v6_engram.h`).

## Deliverable: one compile-time flag `X5V6_ENGRAM_REAL` (0 = today's stand-in, byte-identical behavior; 1 = real path)
Real path (flag 1), all inside the existing hooks:
1. Hash + LBA map (all 128 positions): Engram v2 hash exactly as `e2e_decoder_v1/e2e_core.c:273-303` (`e_hash_o2/o3`; tables
   j=0..3 order 2 heads 0..3 over (prev, cur), j=4..7 order 3 over (prev2, prev, cur); absent context = 8192 = E_VOCAB).
   Row idx -> `lba = 8192 + sum_{i<j} ceil(rows_i/4) + idx/4`, entry `idx%4`, rows 98317 (o2) / 163841 (o3), last LBA 270355.
   Same 8 single-sector `cart_card_rd_dram` reads into `sd_buf`, same scheduling (hold/deferred policies untouched).
   Host test: C hash == `experiments/t64_quality/export_engram_v2.py` `engram_v2_hash` on >= 10,000 random contexts incl. sentinels.
2. Row decode with a deterministic scale sanitizer (card bytes are opaque; SD is READ-ONLY, never write it):
   h = BE16 bytes 32-33 of the 128 B entry; h &= 0x7FFF; e = h >> 10; if e == 0: e = 1; if e > 14: e = 1 + (e - 15) % 14;
   h = (e << 10) | (h & 0x3FF). Identity on every positive normal scale < 1.0 (all contract-valid exporter scales);
   result always finite, positive, normal, < 1.0. Count rewritten scales per token. Nibbles per contract (offset-binary, high = even).
3. `t64_quantize_act` once on the 512-vector (as today), then ONE `rsp_gemv` with a 1024x512 `e_mat` over the fused K/V asset
   (`rsp_gemv` already allows rows=1024: `x5v6_main.c:141`, DOT_BYTES 65536). Outputs: Q6[0..511] = K, Q6[512..1023] = V.
4. CPU epilogue (one shared C header compiled into BOTH the ROM and the host replay, `-O2 -fno-fast-math -ffp-contract=off`, no libm
   exp: use the core's `e_expf`): K/V float = q6 * (act_scale/64) as `benchmarks/n64/kernels/gemv_i4.c:16-31`; rmsnorm(x, h_norm) and rmsnorm(K, k_norm)
   with eps 1e-6: use `t64_rmsnorm` (as `e2e_core.c:156`) if its eps is 1e-6, else a new serial one in the shared header; dot serial FP32;
   gate = 1/(1 + e_expf(-dot / sqrtf(512))); x[d] += gate * V[d].
5. Where it applies: at the existing point (`stream_prepare_layer`, pidx == 1, `sd_pass1_ready`, `x5v6_main.c:587`).
   Prefill positions: steps 1-4 run in full (same SD reads, same compute) but the update is NOT written to `state.x`.
   The 4 timed positions: the update IS written to `state.x` (the real model state that pass 1 reads). So prefill state and the
   `p5_steady` case stay identical to v6, and only the timed tokens depend on card bytes.
6. Assets (deterministic, recorded in the build manifest with sha256): synthetic Wk, Wv FP32 512x512 (fixed seed, N(0, 0.02)),
   quantized per the contract (8x64 tiles, Q15 scale = round_even(max(absmax/7, 1/32768) * 32768) clipped [1, 32767], reject a
   source needing > 32767, requantize ties-to-even against the stored scale, saturate [-8, 7]); fused with `sol11_fusion_pack.py`
   -> `engram_kv_fused.bin` exactly 264,192 B; `engram_norms.bin` = h_norm then k_norm, 512 BE f32 each, = 1 + 0.01*N(0,1) (fixed
   seed). Flag 1 loads these instead of `engram_proj.bin` (RDRAM +131,072 B; must stay <= the build's RDRAM_LIMIT 8,357,228).
7. Timing (window-safe: accumulate in RAM, print only after the window; `window_prints` must stay 0): per timed token log
   `T64BENCH,X5_ENGRAM_TOK,case,rep,j,decode_ticks,quant_ticks,gemv_ticks,epilogue_ticks,engram_ticks,scales_rewritten`
   where gemv_ticks = the whole `rsp_gemv` call (cache wb, submit, wait, inv, unpack). Keep the existing `engram_ticks` and
   X5_SD fields. Flag 0 must also emit X5_ENGRAM_TOK (same sub-stages for the stand-in) so control and real compare like-for-like;
   that is the only flag-0 output change allowed.
8. Post-hoc evidence (after the window): per timed token `T64BENCH,X5_ENGRAM_ROWS,case,rep,j,pos,token,lba=8 values,entry=8,rows=<8x34
   bytes hex, in table order>,x_before_crc,k_q6_crc,v_q6_crc,x_after_crc` (CRC = zlib CRC32 over BE bytes; x as BE f32 bits).
   Keep the existing last-token CPU reference check, now over the fused 1024x512 (CPU `t64_gemv_i4_q6` == RSP, `cpu_ref_match`).
9. Expected outputs: flag 1 keeps the build-time compare for `p5_steady` (must equal v6 expected exactly) and SKIPS it for
   `p5_sd8_hold_steady` (card-dependent), logging ids + logits CRCs instead (existing E2E_TOK lines).

## Host replay + verifier
- `host_oracle.c` (or a new `host_engram_replay.c`) gains a mode: input = weights, prompts, fused asset, norms, and a rows file
  (per timed token the 8x34 bytes from X5_ENGRAM_ROWS). Prefill 0..123 exactly as today (no update); for 124..127 inject the same
  epilogue at the same point (before layer-pass index 1 of the token; add the minimal hook the host path needs). Print per token:
  id, logits CRC, x_before/k/v/x_after CRCs.
- `experiments/t64_quality/verify_heldout_x5_v6.py`: for flag-1 captures (manifest says engram=real) PASS requires: LBA/entry per
  token == recomputed from prompt ids with the real hash; for the last token the logged rows equal the dumped sector bytes at those
  entries; `reread_match=1`; `cpu_ref_match=1`; host replay reproduces every timed token's id, logits CRC and all four stage CRCs;
  `p5_steady` still equals expected. Flag-0 captures verify exactly as today plus parse X5_ENGRAM_TOK.
- `scripts/build_heldout_x5_v6.py`: `--engram {standin,real}` (default standin = today), manifest field `engram`, ROM title/build
  id include it, the committed-sources check unchanged.

## Tests (host)
Hash parity (above); sanitizer table (e=0, 1, 14, 15, 30, 31, sign set, NaN/Inf bit patterns); fused GEMV CPU oracle == the
contract's split-K/V reference on random inputs (bit-exact, all 1024 Q6); epilogue host == epilogue built from the same header
twice (deterministic); replay on a synthetic rows file reproduces a self-generated run; verifier unit tests on synthetic logs
(PASS, one CRC flipped -> FAIL, LBA wrong -> FAIL). Existing `experiments/t64_quality/test_heldout_x5_v6.py` and
`heldout_x5_v6/test_x5v6_*.c` still pass. `python3 -m pytest <your tests> experiments/t64_quality/test_heldout_x5_v6.py -q`
(anaconda python3, repo root).

## Builds (after the commit; the builder refuses dirty sources)
`--output-root /Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/build_sol11_r1/<standin|real> --builds g3l2 g4l2` for both
variants (4 ROMs, same commit). Never stage anything under Tensor64-Private. Report ROM sha256, RDRAM estimate per build, and the
DMEM bytes the `rsp_scaled_i4` overlay owns (from the built ucode symbols; contract claims 0xD10 + 80 = 3,424).

## Finish
Receipt (<= 40 lines): commit ids, test output tail, build summary, DMEM number, any contract point you could not meet and why.
Git: `bash scripts/check_upstream_main_only.sh` first (if it fails only on other agents' dirty files, say so and continue);
shared checkout and index: `git add` only your files; `git commit -m "..." -- <paths>`, never `git add -A`; push to main.
Stop and report instead of guessing if: the host path has no clean injection point, the real hash disagrees with the exporter,
or RDRAM would exceed 8,357,228.
