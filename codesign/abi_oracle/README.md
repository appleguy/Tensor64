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
- `verify_attn.py` -> `attn-parity-report.json`: feeds each pass's dumped input (embedding row / previous post-layer x / post-Engram x, + step embedding) and compares post-attention x bit for bit against the host C dumps. Result: 2560/2560 passes (pos 0..255 x 10 passes, incl. 128 and 255 KV boundary) bit-exact, 0 mismatches. No C-side bug found; the only mismatches during development were oracle bugs (uint8 wraparound in the nibble decode).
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
- `pack_body.py` -> `pack-body-report.json`: own packer (per 8x64 tile fp32 step=absmax/7, q15=rint(step*32768), code=clip(rint(w/step),-8,7), column-group-major tile bytes) vs build bytes. Byte-exact: 7 attention/shared-FFN matrices x 10 layers codes+scales 70/70+70/70 (`weights_full.bin`), attn/ffn/final norms and step_embed, MoE bank 300/300 codes + 300/300 scales (gate=w_gate_up[:, :640].T, up=[:, 640:].T, down=w_down.T), `g3_router.bin` (default_h, early_norm, routers), `engram_norms.bin`. Exporter independence for these holds.
- NOT matching: `g3_rows.bin` (input rows) is not derived from checkpoint `embedding.weight` with this packer: only 5/16384 rows equal; rows 0..7 are identical to each other (= emb row 0 scales), scales elsewhere are 14-36x the embedding's absmax/7. Source tensor unidentified (needs the exporter's input-row builder; oracle just reads the rows). Engram tables/`engram_kv_fused.bin` pack check not done (belongs with the Engram stage, t-train.17.5).
- `chain.py` -> `chain-report.json`: free-running pos 0..254 (128 prompt-prefill positions teacher-forced by prompt ids, then winners fed back): input row, 20 passes/pos (step embed, attention+KV, shared FFN, previous-pos trained top-1 route, routed expert, mix), final norm, head, T75. Only the post-Engram x is read from the dumps (stand-in, `--engram standin`) since the real Engram stage is not on main. Result: 128/128 winners, 128/128 logits CRC (expected-t75.txt), 128/128 pre-Engram x CRC (free-run, real check of all layers incl. KV), 128/128 q6 CRC (host_trace.txt). Run `python3.11 chain.py --json chain-report.json` (~18 s).
- FINDING (t-train.17.3 `verify_attn.py`): the decoder has 20 passes per position (5 groups x 2 loops x 2 layers, step_embed has 20 rows); `verify_attn.py` loops `range(10)` so its "2560/2560" covers groups 0..2 (first 10 of 20 passes) only. `chain.py` runs all 20 and is bit-exact on the Engram-independent outputs, so the attention body is validated through the chain, but the attn report/README claim should read 2560/5120.
- Not done: real Engram stage swap (t-train.17.5 not on main), Engram table pack check.
