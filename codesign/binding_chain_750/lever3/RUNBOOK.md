# G3 lever3 opt-in RSP V-sum: guarded hardware ABBA runbook

**ABBA gate OPEN for the authorized hardware/Sabi seat; coding seat MUST NOT use `--execute`.** The 2026-11-12 headless Ares receipt `ARES_EXACT.json` binds the **actual linked ValueDot_Run** RSP instructions and emulated SP DMAs to the opt-in ROM SHA, passing 128/128 T75, 20,480/20,480 real heads, 1,310,720/1,310,720 int32 outputs and 128/128 full logit CRCs. This coding seat touched no SC64, physical console, SD bank, model server or WRX80. **Only** an operator with an exclusive physical lease may use `--execute`; Ares numeric parity is not a physical speed or guard measurement.

## Fixed A/B artifacts and geometry

| Arm | Relative ROM path | SHA-256 | RSP overlay text/data |
| --- | --- | --- | --- |
| A: existing two 128-position ValueDot commands | `codesign/binding_chain_750/lever3/rom-off/g5l2/x5v6_g5l2.z64` | `9e17ef60fc56fe6ed68ca59971ca4611522d61c835d5faf1828f3fb6a09081d5` | 2,336 / 3,376 B |
| B: opt-in one 256-position ValueDot command | `codesign/binding_chain_750/lever3/rom-on/g5l2/x5v6_g5l2.z64` | `45a6fffc94e526fb1ad3fa78ba125b73a2450aeaf29c72ed183cdc0cd2d524c5` | 2,336 / 3,632 B |

Both ROMs are 66,715,648 B with a 256-token context, 16K vocabulary, 5 groups × 2 layers × 2 loops, 8 attention heads, 704 shared FFN, 640 expert FFN, fast PI and 4,096-B text pad. The A/B pair uses identical trained SFT-A assets and builder source revision except for opt-in injected staged source. The runner validates `ROM_LOCK.json` and `rom-on/vsum-staging.json`; the wrapper without opt-in reproduced a byte-identical A ROM from the direct builder at exactly the same output root. Do not compare build roots or revisions when proving byte identity.

Pinned read-only inputs: trained bank `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin` SHA `ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc`; reference `expected-t75.txt` SHA `b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd`. The SD verifier is `sd_verify_build/sd_file_verify.z64` under the same private working root.

## Required gates before the hardware seat can run

1. **PASS, satisfied for ABBA entry:** `python3 codesign/binding_chain_750/lever3/run_ares_vsum.py` executed the opt-in compiled RSP ValueDot against real trained-bank wcodes and V data, comparing all 64 int32 outputs per head across 128 T75 × 20 visits × 8 heads to the independent checked CPU C sum, then matching 128/128 complete autoregressive CRC lines. `ARES_EXACT.json` records 183,029,760 executed RSP instructions, 368,640 emulated SP DMAs, exact 20,480 heads and SHA-provenance for ROM `45a6fffc...`. Distinct native Ares synthetic randomized and extreme V/W tests passed (5/5 unit tests including original source checks). This **does not** execute the complete N64 ROM or physical SP DMA/cache/guard systems; the physical ABBA still validates those.
2. Require the original T75 **all 128 token IDs and full logit CRCs**, memory guards 255/255, valid RDRAM high-water, verified bank SHA/extent map, and no SP/RSP timeouts. VSum is an exact-numeric transformation; **there is no new sampling contract**.
3. The fixed-point softmax and fused-head rungs are **not hardware candidates**. They change the numeric contract and have neither 128/128 RSP-vs-C parity nor a positive path-price; do not substitute their variant ROMs.

Plan-only preflight (safe, no console imports):
```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 -m unittest -v codesign.binding_chain_750.lever3.test_vsum
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3 -m codesign.binding_chain_750.lever3.tick_vsum
out="/Volumes/NVM/Tensor64-Private/working/b-7bk-lever3-abba-$(date +%Y%m%d-%H%M%S)"
python3 codesign/binding_chain_750/lever3/run_abba_physical.py \
  --output-root "$out"
```

Only **after** the independent RSP emulator gate is satisfied, the authorized hardware seat alone may add `--execute` to that last command, after obtaining the exclusive console lease and confirming its operator scope. It takes a single outer `sc64_session` with the existing reentrant guarded sustained runner, order **A1 → B1 → B2 → A2**. The runner fails closed on mismatched source/ROM hashes, 128-token CRCs, 255 guards, missing RSP parity receipt, stale bank, missing tick rate or pre-existing output. It parks in the session's teardown. No SD bank write or flash is part of the design.

## Scoring and explicit uncertainty

```sh
python3 - "$out/ABBA_SUMMARY.json" <<'PY'
import json,statistics,sys
runs={r['run']:r for r in json.load(open(sys.argv[1]))['runs']}
assert set(runs)=={'A1','B1','B2','A2'}
assert all(r['token_count']==128 and r['full_crc_exact'] and r['guards']==255 for r in runs.values())
a=statistics.mean(runs[x]['ms_per_token'] for x in ('A1','A2'))
b=statistics.mean(runs[x]['ms_per_token'] for x in ('B1','B2'))
print('A ms/token',a,'B ms/token',b,'B-A',b-a)
print('A drift',runs['A2']['ms_per_token']-runs['A1']['ms_per_token'])
print('B repeat drift',runs['B2']['ms_per_token']-runs['B1']['ms_per_token'])
print('750ms target met',b<=750)
PY
```

Collect CPU execute vs wait, **exclusive** RSP and SP-DMA service, PI busy window, queue occupancy, per-head V submit and final wait, output DMA bytes, RDRAM peak and per-token CP0 timing. The earlier stage accumulator's 498.24-ms RSP outstanding is **not** an RSP utilization measurement. Likewise, the conditional Tick VSum price `−0.790 ms/token` is **not** a physical speedup; the simulator has 61,824 diagnostic-zeroed unpriced service events. Even though 5.266 ms of CPU V work would disappear if fully exposed, the known dependency graph forecasts much less wall-clock gain. Require two independent ABBA sessions and reproducible improvement above drift before enabling the opt-in in routine builds. Never promote if a CRC, guard, or bank check fails.

**Single next action:** authorized hardware/Sabi seat runs the protected `A1 → B1 → B2 → A2` ABBA with `--execute` after securing the SC64 lease, collecting physical 128/128 exactness, 255/255 guards, PI/RSP/SP-DMA utilization and ms/token. The headless emulator gate is already OPEN and separately checks hashes, 20,480 real heads and 1,310,720 int32 channels. Neither this coding seat nor any unattended scheduler should execute the hardware runner.
