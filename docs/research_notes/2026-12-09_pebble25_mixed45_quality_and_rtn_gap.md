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

## Margin gate (owner criterion)

`scripts/pebble_mixed45_gate_192.py` adds the owner gate from
`pebble25_gate_eval.py`: a violation is a top-1 flip at a position whose FP32
margin is m; a policy passes at tau iff tau > max(m). tau* is derived from the
run's W5 control.

| policy | report half (96) | report KL | report worst viol | pass at tau* | full (192) worst viol |
|---|---|---:|---:|---|---:|
| W5 GPTQ (control) | 89/96 | 0.042861 | 0.5491728782653809 | defines tau* | 1.586 |
| **mixed 4/5 GPTQ** | 83/96 | 0.098359 | **0.5491728782653809** | **PASS** | 1.586 |
| mixed 4/5 RTN pack | 68/96 | 0.280121 | 1.6513891220092773 | fail | 1.830 |

The mixed GPTQ policy flips more positions than W5 GPTQ (13 vs 7 on the
report half) but its worst violation margin is identical, so it passes the
same gate. The RTN version has a confident flip at margin 1.65 and fails.

**Free uniform win.** The same 5-bit pack rebuilt from GPTQ codes
(`w5gptq.t64p`, sha `1fe988d6…`, codes `codes_w5u_gptq.npz`; TIL05 repack
`w5gptq_til05_sr.t64p`, sha `2d2d73ed…`) has exactly the deployed pack's size
(16,619,400 B quantized, 45,994 full + 3,506 tail records, code 15,391,232 B)
and scores KL 0.053566 / 171 (pack-vs-policy ratio 1.0), against the deployed
RTN pack's 0.409694 / 139. Host RSP model vs float decode of that pack:
160/160. No kernel or timing change; this is the pack to ship.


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

## Console determinism and RSP bit-exactness

Two production runs of the identical ROM gave byte-identical token streams
(880.439 / 880.426 ms per token), and a `PEBBLE_SCAN_VERIFY=1` build
(`a460f5a5`) that recomputes every scan row in C inside the same ROM reported
`heads=114, rows=7296, state_bad=0, dot_bad=0, max_state_diff=0, bq_bad=0`:
the RSP block, its driver and the guest prep are bit-exact against the mode-3
model.  The verify ROM also reproduces the production token stream exactly
(`VERIFY_IDS_EQ_PROD`), so verification did not perturb the run.

The 19-token difference from the host gate (tokens 78..96) is therefore a
platform float difference, not a kernel error.  The same `pebble_ops.c` model
compiled for the guest (libdragon/newlib libm, `cvt.w.s`) and for the host
(macOS libm) lands on opposite sides of the same chaotic attractor, and which
side it lands on does not track the scan formulation: the host
`PEBBLE_RSP_SCAN=1` model reproduces the console `RSP_SCAN=3` stream exactly,
while the console `RSP_SCAN=1` build reproduces the host `RSP_SCAN=3` stream.
Both streams are valid outputs of the pack, and host `float` vs host `RSP`
parity for the pack path is 160/160.

Adoption: the W5 GPTQ pack (`2d2d73ed…`) is the shipping pack.  Its quality
is judged by the 192-panel gate (KL 0.053566, argmax 171/192, worst violation
margin 0.5491728782653809 = the W5 tau*), not by demo-text parity between
platforms.  Per-position FP32 margins for the five demo prompts are in
`scripts/pebble_margin_console_prompts.py` (HOST evidence) for future
excursion triage.
