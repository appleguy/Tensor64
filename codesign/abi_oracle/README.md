# abi_oracle (t-train.17): independent oracle for the SFT-A packed ABI

`oracle.py` is numpy/zlib only (no exporter, QAT trainer or C imports; torch only reads the checkpoint pickle in verify/pack_check).
Formulas come from the ABI contract (EXPORT_ABI.md, kernel semantics), cross-checked with `two_position_host/numerics/query_reference.py`.

Commands (cwd `codesign/abi_oracle`):
- `python3 -m unittest test_oracle` : tile decode, RNE ties + clamp, reciprocal quantization, per-group floor of negative Q6, T75 rank modes/ties, >256-position full history, EOS, CRC.
- `/opt/homebrew/bin/python3.11 verify.py --json parity-report.json` : head stage from C-captured pre-final-norm hidden + packed `z3_head.bin` + checkpoint `final_norm.weight`; audits `expected-t75.txt`.
- `/opt/homebrew/bin/python3.11 pack_check.py` : re-quantizes checkpoint `head_a/head_b` (stored [in,out]) and compares to the packed bytes.

Results (2026-11-13): see `parity-report.json`, `pack-check-report.txt`.
- Head stage, T75 steps 0,1 (captured runtime hidden, cap dir b-wza2-t75-20261113-v2): Q6 16384/16384 equal, float logits bit-equal, logit CRC `9e56d48b`/`671f6a47` = expected rows 0/1, T75 winners 468/1416 = expected.
- Packing: head_a and head_b scales 100% and codes 100% equal to z3_head.bin with per-8x64-tile scale = fp32 absmax/7 (q15 = rint(step*32768)), code = clip(rint(w/unrounded step),-8,7). Rounding w/ the q15-rounded step instead gives 99.73%/99.91% (not what the exporter does).
- expected-t75.txt: 128 rows, steps contiguous, input[k]==out[k-1], first input = last prompt id 6, EOS (id 1) at steps 20, 28, 56 and stream continues past EOS (replay semantic).
- No mismatch found; neither side was wrong in anything covered.

Not covered (needs the decoder body, next step): attention/RoPE/KV-int8 body, MoE top-1 previous-token router and its ties, shared FFN, Engram bank lookups/hash, 128->256 position KV rollover in the body. Ids and CRCs for steps 2..127 therefore remain unreproduced by the oracle, and the physical-seed acceptance is not yet met by this oracle (no hw-sonnet request filed).

## Body slices
- `fp32.py`: shared float32-exact primitives (expf, sequential sums, norm+quant, packed GEMV epilogue, weights_full.bin and g3_rows readers). Reuse from FFN/MoE and Engram slices.
- `body_attn.py` (t-train.17.3): RMSNorm+13-bit quant, WQ/WK/WV, rope, int8 KV store in the packed planar-K/linear-V layout, per-head q quant (divide+RNE), int dots, float32 score chain, expf softmax, 15-bit weight quant, WO, residual.
- `verify_attn.py` -> `attn-parity-report.json`: feeds each pass's dumped input (embedding row / previous post-layer x / post-Engram x, + step embedding) and compares post-attention x bit for bit against the host C dumps. Result: 5120/5120 passes (pos 0..255 x 20 passes: 5 groups x r x l, incl. 128 and 255 KV boundary) bit-exact, 0 mismatches. No C-side bug found; the only mismatches during development were oracle bugs (uint8 wraparound in the nibble decode).
- Tests: `python3 -m unittest test_body_attn test_oracle`.

## FFN + MoE router stage (t-train.17.4)
`ffn_moe.py` (numpy, reuses oracle.py helpers; no exporter/trainer/C imports) + `check_ffn.py` (bisect vs per-pass dumps) -> `ffn-parity-report.json`.
Run: `/opt/homebrew/bin/python3.11 check_ffn.py --dump /Volumes/NVM/Tensor64-Private/working/abi-oracle-dumps-20261113 --build <lever9 build-off-direct-archive/g5l2> --out ffn-parity-report.json` (~13 s).
Stages, each fed the dumped stage input, compared bit-for-bit (f32 bit patterns): shared FFN (ffn_norm+quant, gate/up, swiglu F=704, down) vs kind 3; router (rmsnorm(x+shared) * early_norm, 10x10 sequential-f32 dots, strict-max top-1 with tie=error, gate=1/sum(e_expf(l-best))) vs kind 8 and vs next pos kind 5; routed expert (bank record, swiglu F=640, down) vs kind 4; mix `x+(shared+routed*gate)` vs kind 1.
Result, pos 0..255 (= T75 steps 0..128 are pos 127..255, incl. the 128/256 rollover): shared 5120/5120, router logits+gate 257/257 (256 next-pos + initial default_h), router ids 256/256, route vs next-pos kind 5 5120/5120, routed 5120/5120, mix 5120/5120. No mismatch; neither oracle nor C wrong in anything covered. No router ties occurred in the trace (C returns failure on a tie; oracle raises).
Not covered here: attention/KV (t-train.17.3), Engram, embedding/step-embed input, full-chain composition.

## Engram (t-train.17.5)
- `engram.py`: hash (uint32 wrap, per-table prime moduli, sentinel 16384 for absent context), bank offsets (table-sequential 512 B sectors, 15 x 34 B rows), exact binary16 scale decode (no sanitizer on this path), nibble dequant (high nibble = even element), fused K|V GEMV on the Q13-quantized rows, serial float32 RMSNorm/dot, sigmoid gate via `fp32.expf`, `x += gate*V`. Entry point `engram_stage(x, pos, (EngramState, ids)) -> x`.
- `verify_engram.py` -> `engram-parity-report.json`: for pos 0..255 the dumped pre-Engram x gives decoded rows, K|V q6 and post-Engram x all bit-equal to the host C dumps (0 mismatches in each). The bank bytes are read from `exp-e1/sol11_bank.bin` directly with the oracle's own hash/offset math. No C-side finding.
- Tests: `python3 -m unittest test_engram`.

## Full chain + body pack check (t-train.17.6)
- `pack_body.py` -> `pack-body-report.json`: own packer (per 8x64 tile fp32 step=absmax/7, q15=rint(step*32768), code=clip(rint(w/step),-8,7), column-group-major tile bytes) vs build bytes, all byte-exact: 7 attention/shared-FFN matrices x 10 layers codes+scales (70/70 + 70/70, `weights_full.bin`), attn/ffn/final norms + step_embed, MoE bank 300/300 codes + 300/300 scales (gate=w_gate_up[:, :640].T, up=[:, 640:].T, down=w_down.T), `g3_router.bin`, `g3_rows.bin` (embedding packed as 16384x512 8x64 tiles, so the 8 rows of a tile share scales; low nibble = even column), `engram_norms.bin`, `engram_kv_fused.bin` (k_proj rows then v_proj rows, same tile packer), and all 12,583,088 touched Engram bank rows (per row: scale=fp16(absmax/7) RNE, code=clip(rint(w/fp16 scale),-8,7)+8, high nibble = even element). Run `python3.11 pack_body.py --json pack-body-report.json` (~70 s). The oracle's inputs are independent of the exporter.
- `chain.py` -> `chain-report.json`: free-running pos 0..254 (prompt ids teacher-forced for pos<=127, then winners fed back), no per-pass dump state: input row, 20 passes/pos (step embed, attention+KV, shared FFN, previous-pos trained top-1 route, routed expert, mix; Engram after pass 0 via `engram.py`), final norm, head, T75. Result with the real Engram stage: 128/128 winners, 128/128 logits CRC and pre-Engram x CRC, 128/128 K, V and post-Engram x CRC (expected-t75.txt), 128/128 q6 CRC (host_trace.txt). `--engram standin` instead reads the dumped post-Engram x. Run `python3.11 chain.py --json chain-report.json` (~20 s).
- FINDING (t-train.17.3 `verify_attn.py`): the decoder has 20 passes per position (5 groups x 2 loops x 2 layers; step_embed has 20 rows) but `verify_attn.py` loops `range(10)`, so its "2560/2560" covers only the first 10 of 20 passes. `chain.py` runs all 20, so the attention body is validated through the chain; the attn report should read 2560/5120 standalone.

## Edge tests + second-prompt prediction (t-train.17.7/.8)
- `edge/edge_probe.c` includes the real host `e2e_core.c` (attention(), store_kv(), e_expf) and `g3_trained_router.h` from the archived SFT-A source and runs synthetic inputs; `edge/test_edge.py` runs the same inputs through the oracle and compares bit for bit. Run (cwd here): `/opt/homebrew/bin/python3.11 -m unittest edge.test_edge` (3 tests, ~1 s). Covers: exact top-1 router tie (C returns false, oracle raises; same inputs tie/no-tie, initial and previous-hidden paths; tie below the max is accepted by both); q quant RNE halfway (max=8191 so qs=1, k+0.5 -> even, clamp, negatives) and divide vs reciprocal-multiply (C and oracle divide; the attn_gqa.c kernel multiplies by 1/qs and differs on random data, so the test discriminates); KV int8 store halfway; softmax + 15-bit weight quant at n=1,2,127,128,129,255,256 with random/zero/tiny scores.
- Seed: the ROM has no runtime seed. T75 is deterministic; the only input is `prompts.bin` (128 ids, baked into the ROM fsroot by the builder `--prompts`). A different prompt = rebuild with `--prompts seed2-prompt.json` (same bank, same extents).
- `chain.py --prompt-json seed2-prompt.json --predict seed2-prediction.txt` writes the oracle's 128 rows (step input out logits_crc pre_engram_crc k_crc v_crc post_engram_crc 0, expected-t75.txt format) for prompt `t17-seed2-rand126` (ids [0,5] + 126 ids from numpy default_rng(2).integers(2,8192), all <8192).
