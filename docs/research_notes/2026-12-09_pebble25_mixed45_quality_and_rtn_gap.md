# Pebble-25M: mixed 4/5-bit quality, and the round-to-nearest pack is 7.6x the gate

Seat `tensor64-lead`, 2026-12-09. **Evidence class: HOST** (FP32 torch
reference vs weights dequantized from each pack's own bytes, mac.local). No
console, RSP or ROM claim.

## Why

The next structural lever on the console is fewer code bytes per token. The
5-bit pack is 15,391,232 B of code; a 4-bit share cuts it by 20 % of the
selected tensors' bytes. The per-tensor single-W4 sensitivity receipt
(`PEBBLE25_QUANT_SENSITIVITY.json`) says which tensors tolerate 4 bits.

## Method

`scripts/pebble_rtn_vs_gptq_192.py` on the pinned FP32 checkpoint
(`snap-base`, sha256 `6bf534a8…`), 8 prompts x 24 positions = 192, GPTQ
group-64 control, identity control KL 0 (192/192). The pack row dequantizes
the built pack's own bytes with `scripts/pebble_pack_ref.py`.

```
python3 scripts/pebble_rtn_vs_gptq_192.py --snap ~/T64-build/pebble-work-20261201/snap-base \
  --pack PACK --policy POLICY \
  --probe-dir ~/T64-build/pebble-work-20261201/archive/paperclip-workspace/lead/pebble25-opt/w5-format-probe \
  --src /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121 --out RESULT.json
```

## Results

| policy | pack sha256 | GPTQ KL / argmax | pack RTN KL / argmax |
|---|---|---|---|
| uniform W5 (deployed pack `w5g64.t64p`) | `039af9ab…` | 0.053566 / 171 | **0.409694 / 139** |
| mixed 4/5 safe (`mix45safe.t64p`) | `85ada194…` | **0.148266 / 162** | 0.292501 / 135 |

The uniform-W5 GPTQ control reproduces the published gate (0.053529 / 171 of
192), so the harness is the same one that defined tau* = 0.54917. But the
**deployed pack is round-to-nearest**, and its KL is 7.65x the GPTQ control
with 32 fewer argmax matches. The console's 160/160 id gate compared the ROM
against the host decode of that same RTN pack, so it could not see this gap.

The mixed policy is 4-bit on 16 low/medium-sensitivity tensors (all except
`wte`, `blocks.3.wqkv`, `blocks.7.wqkv`, `blocks.3.fc1`,
`blocks.2.mixer.out_proj`, which stay 5-bit). Its GPTQ control is worse than
uniform W5 GPTQ (0.148 vs 0.054) but **better than the deployed RTN W5 pack on
both metrics** (0.148 vs 0.410 KL, 162 vs 139 argmax).

## Bytes

TIL05 code is 15,391,232 B (45,994 full 320-B records + 3,506 tail 192-B
records). Moving 16 tensors to 4 bits saves 20 % of their code shares =
**2,176,768 B**, leaving ~13.21 MB of code (+0.79 MB scales). At the measured
21.5 MB/s PI rate that is ~101 ms less PI busy; the RSP scan cost per group
rises because the kernel must unpack nibbles, so the wall gain is smaller.

## Decision

Build the mixed 4/5 pack from **GPTQ codes** at those widths, not RTN:

```
python3 scripts/pebble_gptq_codes.py --snap <snap> --policy policy_mix45_safe.json \
  --probe-dir ... --src ... --out codes_mix45.npz
python3 scripts/build_pebble_pack.py --model 25M --source <snap>/model.safetensors \
  --out mix45safe.gptq.t64p --policy policy_mix45_safe.json --codes codes_mix45.npz
```

That pack must score ~0.148 / 162 on the same panel (the GPTQ row above); if
it does, the gate question is only whether its top-1 flips sit inside
tau* = 0.54917. The margin analysis is the next step, before the TIL06 nibble
repack and the 4-bit RSP entry.

Artifacts on mac.local: `~/T64-build/pebble-work-20261201/RESULT_w5u_192.json`,
`RESULT_mix45safe_192.json`, `policy_w5u.json`, `policy_mix45_safe.json`,
`~/T64-build/packs-sr/{w5g64,mix45safe}.t64p`.
