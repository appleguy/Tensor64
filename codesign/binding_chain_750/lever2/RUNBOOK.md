# b-7bk lever2: physical G3 K-bank A/B in one SC64 session

**Hardware owner only, after the current console lease owner releases it.** Nothing in this coding task touched, flashed or probed the console. This is an opt-in *diagnostic* rather than a justified 750-ms performance claim: calibrated Tick currently forecasts a small regression. Do not promote the candidate unless physical T75 exactness, safety, and paired timing beat A reproducibly.

## Fixed pair, same trained SFT-A bank and sampler

| Arm | Path relative to Tensor64 | ROM SHA-256 |
| --- | --- | --- |
| A (unchanged, builder flag off) | `codesign/binding_chain_750/lever2/rom-off/g5l2/x5v6_g5l2.z64` | `23f1b9e5ebff7b739eef6d3ce4a9ec204ae06b289da55a546080caad72f0a8b7` |
| B (1KiB Key banks, flag on) | `codesign/binding_chain_750/lever2/rom-on/g5l2/x5v6_g5l2.z64` | `d5bffebfeb6fc87064b987a3691020673fe99890d911544533d3fd11b7098304` |

Both are **66,715,648 bytes**. Their source commit/build flags and trained inputs are captured in each `g5l2/manifest.json`. They use exactly the same output-root-independent source/model assets and default T75 sampler, and the host replay has passed **128/128** for both (the host replay does *not* execute the changed guest RSP code). Do not substitute an earlier physical baseline ROM because different build-root paths, link layouts, or source revision stamps would confound a controlled A/B.

Pinned SD bank: `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin`, SHA-256 `ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc`. The unchanged verifier is `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64`; the 128-row T75 reference is `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt`, SHA-256 `b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd`.

## One-session ABBA procedure

The dedicated runner `run_abba_physical.py` wraps the existing, guarded `run_sustained_physical.main()` four times **inside one outer `sc64_session`**. The existing inner `sc64_session` is already reentrant in the same process, so there is one exclusive lease and one final automatic park/teardown. Each run independently uploads the known SD verifier, requires matching bank SHA and extent records, runs its ROM, reads the protected SRAM payload, checks 128/128 token IDs and logit CRCs, 255/255 heap/stack guards, and stops immediately on any failure. No SD bank replacement, bitstream write, or firmware flash is necessary. A failed run still unwinds through the outer session's park.

Run in the hardware-owner seat **only**:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
out="/Volumes/NVM/Tensor64-Private/working/b-7bk-lever2-abba-$(date +%Y%m%d-%H%M%S)"
# Pure host preflight: hashes files, never contacts console or creates output.
python3 codesign/binding_chain_750/lever2/run_abba_physical.py --output-root "$out"
# Physical hardware owner only, after securing the console window:
python3 codesign/binding_chain_750/lever2/run_abba_physical.py --output-root "$out" --execute
```

Order is **A1, B1, B2, A2**. The program creates `A1/`, `B1/`, `B2/`, `A2/`, each with `inputs.json`, `guest_usb.log`, `telemetry.txt`, `result.json`, and capture artifacts. It writes `ABBA_SUMMARY.json` only after all four exact/guard gates pass; its `ms_per_token` derives from the 128-token T75 summary at the guest-reported CP0 tick frequency. One plan-only invocation was completed in the coding lane; `--execute` was **not** used.

## Score without interpreting an absent counter as zero

```sh
python3 - "$out/ABBA_SUMMARY.json" <<'PY'
import json,statistics,sys
x=json.load(open(sys.argv[1]))
r={v['run']:v for v in x['runs']}
assert set(r)=={'A1','B1','B2','A2'}
assert all(v['token_count']==128 and v['crc_exact'] and v['guards']==255 for v in r.values())
assert all(isinstance(v['ms_per_token'],(int,float)) for v in r.values())
a=statistics.mean([r['A1']['ms_per_token'],r['A2']['ms_per_token']])
b=statistics.mean([r['B1']['ms_per_token'],r['B2']['ms_per_token']])
print('A mean ms/token:',a,'B mean ms/token:',b,'B-A:',b-a)
print('control drift A2-A1:',r['A2']['ms_per_token']-r['A1']['ms_per_token'])
print('candidate repeat drift B2-B1:',r['B2']['ms_per_token']-r['B1']['ms_per_token'])
print('750ms pass:',b<=750.0)
PY
```

Check the actual `result.json` and `telemetry.txt` for **128 exact IDs/CRCs, 255 guards, zero guest errors, bank extents/SHA and RDRAM sampled high-water below the guard limit**. The existing sustained ROM may not include exclusive physical RSP/SP-DMA counters. Report those as **unavailable** unless a separate calibrated capture supplies them; do not substitute Tick utilization for hardware busy fractions. PI-window fractions from prior baselines are *windows*, not independent occupied-resource service. If the A1→A2 drift is comparable to the B gain, or B fails any guard/CRC, **reject**; require another independent ABBA session before promotion even for a positive first result. Never enable the builder flag by default based only on this one session.

## No-console verification

```sh
python3 -m unittest -v codesign.binding_chain_750.lever2.test_kbank1024 codesign.binding_chain_750.test_attention_fusion
python3 benchmarks/n64/g3_champ16k_runtime_v1/test_sustained_staging.py
cmp codesign/binding_chain_750/lever2/host-off-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
cmp codesign/binding_chain_750/lever2/host-on-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
shasum -a 256 codesign/binding_chain_750/lever2/rom-{off,on}/g5l2/x5v6_g5l2.z64
python3 codesign/binding_chain_750/lever2/run_abba_physical.py --output-root codesign/binding_chain_750/lever2/unused-plan-only
```

The original and modified builder at **identical output-root and source SHA `9069c393`** produced byte-identical default-off ROM SHA `e5547a076d77dbe9384472a34730ecc39d436fb3e3c57fe1a08211e8465ef06f`. The paired A/B ROMs use a different root and earlier embedded source SHA `43078b7e`; comparing ROMs across roots or Git revision stamps is not a valid default-off identity test.
