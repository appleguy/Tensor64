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
