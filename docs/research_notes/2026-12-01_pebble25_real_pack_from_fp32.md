# Pebble-25M: real λ=0.01 pack from the pinned FP32 checkpoint (t64-lead, 2026-12-01)

> **Correction (same day):** this pack was quantized by round-to-nearest. Its quality is
> **2.6× worse KL** than the adopted GPTQ policy (0.0458 vs 0.0176 bits, 172 vs 175/192). Use
> the GPTQ pack `9589ebb2…` from `2026-12-01_pebble25_gptq_pack.md`. Byte counts, histogram, RSP
> count and exponent-floor results below hold for both packs.

**Evidence class:** HOST build + SIM-PIPE-UNVALIDATED count. No console run (console
parked, see `2026-12-01_console_boot_diagnosis.md`).

Closes next-action 2 of `2026-12-01_pebble25_rsp_tile_gemv.md` §8. Until now every
Pebble-25M number came from a *policy-shaped* pack that re-quantized the W6 archive.
The Mac Pro is now open for N64 work (owner, 2026-12-01), so the real pack was built
there from the pinned checkpoint.

## Inputs
- Checkpoint `basically-ai/Pebble-25M` rev `9abce57d`, mac.local
  `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble-checkpoint-pinned-20261123/pebble25-base-model.safetensors`,
  102,933,896 B, SHA-256 `6bf534a800165b6b79e1951a1cf743080f13268c81d0e58957b01d3a28188038`
  (matches the pin, recomputed 2026-12-01T18:52Z).
- Policy `archive/paperclip-workspace/lead/pebble25-opt/PEBBLE25_POLICY_DECISION.json`
  (adopted λ=0.01).
- Scripts from main `f4e580dd1`, rsynced to mac.local `~/T64-build/pebble-real-20261201/`.

## Commands (mac.local, `nice -n 10`)
```sh
python3 scripts/build_pebble_pack.py --model 25M --source <checkpoint> \
  --out out/pack.real.t64p --manifest out/pack.real.manifest.json \
  --policy archive/paperclip-workspace/lead/pebble25-opt/PEBBLE25_POLICY_DECISION.json
python3 scripts/pebble_tile_repack.py --pack out/pack.real.t64p --out out/pack.real.tiles.t64
python3 scripts/predict_pebble_rsp_gemv.py --pack out/pack.real.t64p out/rsp_gemv_prediction.real.json
```
The build took 0.76 s wall with a 660 MB peak footprint.

## Results
| item | real pack (FP32 source) | policy-shaped pack (W6 source) |
|---|---|---|
| archive bytes | 18,601,552 | 18,601,552 |
| archive SHA-256 | `15c3419678c3f747fb58b3ccbcbc544617d1d55c30f13df70384f6cb2295cb30` | `1ddf4211…` |
| quantized bytes | **18,361,720** (17,570,320 code + 791,400 scales) | 18,361,720 |
| width bytes 4b / 5b / 6b | 194,560 / 6,630,000 / 10,745,760 | identical |
| tensors (quantized) | 68 (21) | — |
| worst per-group rel. error | 6.975e-02 (4-bit g64) | — |
| tile pack SHA-256 | `5c4fc801f6d705be0ec4f723113099f71e60794576950a3c4f6ef1bddefec89c` (repack round-trip check passed) | `1806bb46…` |
| FP16 scale exponent range | **16..25** (RSP Q15 floor is 10: pass) | 16..25 |
| RSP GEMV count (SIM-PIPE) | **39,936,068 cycles**, 1.3758 instr/code, 16.06 % headroom vs 47,579,207 | identical |
| prediction JSON SHA-256 | `bf41f8abe022f702fa2e96870e21193a2712ec9bcf29bb611bfa77693282f5cc` | — |

## Reading
- The adopted λ=0.01 policy produces exactly the budgeted 18,361,720 B from the real
  weights. The policy-shaped pack's size and histogram were therefore exact
  predictions, not approximations.
- The RSP count depends only on the width histogram, so the 39.94 M-cycle / 0.639 s
  per token SIM-PIPE estimate now holds for the real weights. It is still unvalidated
  on hardware.
- The real scales clear the inline Q15 conversion's exponent floor with margin
  (minimum 16 vs 10). The `lhu` + floor fix from `dae88c6b4` holds for real weights.

## Still open
- Quality on the real pack: KV-INT8 fidelity and token agreement on the 192-position
  quality set with this pack (next-action 3).
- RSPQ dispatch and activation-permutation prologue vs the 0.122 s/token slack (next-action 5).
- Physical run once the console boots again.

Artifacts stay outside git, in mac.local `~/T64-build/pebble-real-20261201/out/`.
