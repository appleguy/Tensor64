# Pebble-25M: the shipped packer was round-to-nearest; the adopted quality needs GPTQ

t64-lead, 2026-12-01. **Evidence class: HOST** (FP32 torch reference vs weights dequantized from
each pack's own bytes, mac.local). No console run.

## Finding
The adopted λ=0.01 policy's quality of record (KL 0.017615 bits, argmax 175/192,
`archive/.../w5-format-probe/PEBBLE25_CHOSEN_POLICY_192.json`) was measured with **GPTQ** group-64
quantization (`gptq_group64.py`, damp 0.01, three calibration prompts). `scripts/build_pebble_pack.py`
quantized with **round-to-nearest** absmax. Same widths, same bytes, different codes. The
"real pack" note from earlier today (`2026-12-01_pebble25_real_pack_from_fp32.md`) therefore shipped
an RTN pack whose quality had never been measured.

## Measurement (192-position panel, same harness, same FP32 references)
`scripts/pebble_rtn_vs_gptq_192.py`; identity control KL 0, 192/192.

| weights | mean KL (bits) | max KL | argmax | pack SHA-256 |
|---|---:|---:|---:|---|
| GPTQ policy, in-memory (control; receipt 0.017615) | 0.0176320 | 0.1241 | 175/192 | — |
| **RTN pack** (`build_pebble_pack.py` before this change) | **0.0457841** (2.60×) | 0.2242 | 172/192 | `15c34196…` |
| **GPTQ pack** (`--codes`, this change) | **0.0176320** (1.000×) | 0.1241 | 175/192 | `9589ebb2357b173a80d7ce72d8308aad3c7c40788f17f6917b5645148722d509` |
| reference: uniform W5 GPTQ (16,619,400 B) | 0.053529 | — | 171/192 | (receipt) |

The RTN pack spends +10.5 % bytes over uniform W5 for almost none of the quality gain. The GPTQ pack
built from its own bytes reproduces the measured policy exactly. The control is 0.1 % off the
receipt with argmax exact; this torch is 2.15, and the receipt's torch version is unrecorded.

## Change
- `build_pebble_pack.py --codes NPZ`: matrices present in the npz use the external signed codes
  and real fp16 scales. They are stored as scale×1024 (exact in fp16) in the unchanged
  T64PBL01 layout, and the existing pack/unpack round-trip check still applies. The manifest records
  `external_codes`. Without `--codes`, behaviour is unchanged.
- `scripts/pebble_gptq_codes.py`: reproduces the archived GPTQ quantization for a width policy and
  writes the npz (`0d5649d8…` for λ=0.01).
- `scripts/pebble_rtn_vs_gptq_192.py`: puts any built pack on the 192 panel next to the GPTQ control.

## GPTQ pack downstream checks
- Bytes: 18,601,552 archive, **18,361,720 B quantized**, widths 194,560 / 6,630,000 / 10,745,760:
  identical to RTN, so the RSP count (39,936,068 cycles) and every ledger s/token are unchanged.
- FP16 scale exponents **15..25** (RSP Q15 floor 10). `pebble_tile_repack.py` passes and
  round-trips. Tile pack SHA-256 `b224bcc890306eeafc99ea161d86f3e694f6d1589b168ee4b642dea2b37dd25e`.
- Host demo on the GPTQ pack: greedy still loops ("I'm sorry, I'm sorry, …"), and the sampling
  decoder (`2026-12-01_pebble25_sampling_decoder.md`) removes the loops.
- N64 ROM with the GPTQ pack + sampling: mac.local
  `~/T64-build/pebble-rom-20261201/benchmarks/n64/pebble25_demo/pebble25_demo.z64`, 18,989,056 B,
  SHA-256 **`0d425a7e998b5d5f6d6290b101bfdca7c44b51d44b6e673602c6d15c274f694e`** (built from `b9c53e489`, build id `b9c53e489+sample-gptq`). This supersedes
  `ffeb539f…` (RTN) for the on-site visit.

## Reproduce (mac.local, `~/T64-build/venv-pebble`: torch 2.15, safetensors, tokenizers)
```sh
P=archive/paperclip-workspace/lead/pebble25-opt
python scripts/pebble_gptq_codes.py --snap <dir with pinned model.safetensors, config, tokenizer> \
  --policy $P/PEBBLE25_POLICY_DECISION.json --probe-dir $P/w5-format-probe \
  --src /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121 --out codes.npz
python scripts/build_pebble_pack.py --model 25M --source <checkpoint> --out pack.gptq.t64p \
  --policy $P/PEBBLE25_POLICY_DECISION.json --codes codes.npz
python scripts/pebble_rtn_vs_gptq_192.py --snap ... --pack pack.gptq.t64p --policy ... \
  --probe-dir $P/w5-format-probe --src ... --out RESULT.json
```
Results: mac.local `~/T64-build/pebble-quality-20261201/RESULT_{pack_vs_gptq,gptqpack}_192.json`.
