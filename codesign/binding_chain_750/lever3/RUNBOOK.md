# G3 lever3 opt-in RSP V-sum: guarded hardware ABBA runbook

**Hardware owner only. Not authorized for execution yet.** This coding run touched no SC64, physical console, SD bank, model server or WRX80. **Do not pass `--execute`** until independently demonstrated that the candidate RSP ValueDot output matches the 256-position checked C oracle over the *actual trained-bank T75* on a headless RSP emulator. The native 128-case synthetic C test and the CPU host T75 replay do **not** prove execution of the changed RSP assembly. The provided runner refuses execution without an explicit RSP-vs-C Ares proof.

## Fixed A/B artifacts and geometry

| Arm | Relative ROM path | SHA-256 | RSP overlay text/data |
| --- | --- | --- | --- |
| A: existing two 128-position ValueDot commands | `codesign/binding_chain_750/lever3/rom-off/g5l2/x5v6_g5l2.z64` | `9e17ef60fc56fe6ed68ca59971ca4611522d61c835d5faf1828f3fb6a09081d5` | 2,336 / 3,376 B |
| B: opt-in one 256-position ValueDot command | `codesign/binding_chain_750/lever3/rom-on/g5l2/x5v6_g5l2.z64` | `45a6fffc94e526fb1ad3fa78ba125b73a2450aeaf29c72ed183cdc0cd2d524c5` | 2,336 / 3,632 B |

Both ROMs are 66,715,648 B with a 256-token context, 16K vocabulary, 5 groups × 2 layers × 2 loops, 8 attention heads, 704 shared FFN, 640 expert FFN, fast PI and 4,096-B text pad. The A/B pair uses identical trained SFT-A assets and builder source revision except for opt-in injected staged source. The runner validates `ROM_LOCK.json` and `rom-on/vsum-staging.json`; the wrapper without opt-in reproduced a byte-identical A ROM from the direct builder at exactly the same output root. Do not compare build roots or revisions when proving byte identity.

Pinned read-only inputs: trained bank `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin` SHA `ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc`; reference `expected-t75.txt` SHA `b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd`. The SD verifier is `sd_verify_build/sd_file_verify.z64` under the same private working root.

## Required gates before the hardware seat can run

1. Independently run the **modified RSP** ValueDot 16-chunk / 256-token command in a headless simulator using the true trained-bank wcodes and V bytes for all 128 T75 samples. Compare all 64 output int32s per head across 20 layer visits × 8 heads, not merely a token CRC. Compare exact output against `lever3/vsum_c_reference.c` and the original two-half host reference. Include extremes, negative V, zero weights, SP DMA output, final cache fence and guard bounds. Bind the result to ROM SHA `45a6fffc...` and record in `ARES_EXACT.json` with `rom_sha256`, `rsp_overlay_executed: true`, `reference: "lever3/vsum_c_reference.c"`, `cases: 128`, `exact: 128`, `fp32_t75_crc_exact: 128`, plus full trace/provenance and simulator command. **Do not manufacture this file** based on the native C-only oracle.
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

**Single next action:** headless RSP-vs-C 128/128 proof with the real trained-bank head inputs; only then schedule the guarded ABBA.
