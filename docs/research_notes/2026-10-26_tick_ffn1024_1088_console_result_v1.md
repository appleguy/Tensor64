# Tick FFN width test at 1024 and 1088: physical result (2026-10-26 1:02 AM PDT)

Held-out comparison against the corrected registration `2026-10-25_tick_ffn1024_1088_prediction_registered_v2.md`, committed on the predictor branch as `795a4b74846c0cc7ac3b076c8d6b1f044c1a218e` at 11:43:15 PM PDT on 2026-10-25. The earlier v1 registration (`4ec66650fe4f23787e61961953a3c7e55d598cdb`) is superseded for the primary case. Widths 1024 and 1088 were built only after the corrected commit and measured in the registered order `ctrl_r1`, `f1024_r1`, `f1088_r1`, `f1088_r2`, `f1024_r2`, `ctrl_r2`.

## Verdict

**MEASURED-PHYS primary means for all three widths are inside their registered SIM-TICK sensitivity bands. The measured paired drop is 7.591 ms larger than Tick predicts at width 1024 and 1.690 ms larger at 1088. The pre-registered CPU-stage residuals match neither the smooth nor the 4 KiB-step model, so this result does not establish a general faster-than-Tick drop or a cache threshold.**

The four CPU stage counters associated with the FFN path (`act`, `quant`, `epilogue`, `norm`) show a measured drop 3.721 ms faster than Tick from 1344 to 1024, but 1.007 ms slower than Tick from 1344 to 1088. The wider CPU-stage residual vector does not reconcile with the separate aggregate CPU-busy residual; the registered attribution rule therefore rejects a cache-step conclusion pending stage-accounting reconciliation.

| FFN | footprint | registered SIM-TICK ms/token | sensitivity band | measured p5_steady mean | runs | point residual |
|---:|---:|---:|---:|---:|---|---:|
| 1344 control | 5,376 B | 822.460469 | 813.327844–833.294620 | 821.280363 | 823.075115, 819.485611 | -1.180107 |
| 1024 | 4,096 B | 719.682560 | 690.681999–748.683121 | 710.911488 | 712.235264, 709.587712 | -8.771072 |
| 1088 | 4,352 B | 740.198475 | 710.377277–770.019673 | 737.328192 | 739.104363, 735.552021 | -2.870283 |

The registered bands are source-derived sensitivity ranges, not confidence intervals. All three measured means are inside them.

| width minus 1344 | measured paired delta | registered paired delta | paired residual |
|---:|---:|---:|---:|
| 1024 | -110.368875 ms (-13.44%) | -102.777909 ms (-12.50%) | **-7.590965 ms** |
| 1088 | -83.952171 ms (-10.22%) | -82.261995 ms (-10.00%) | **-1.690176 ms** |

## Registered CPU-stage residual score

`r_s(w)` is measured CPU-owned stage work minus Tick CPU-owned stage work, in ms/token; `R(w)` is the sum over CPU-owned stages. Physical stage work uses the four `p5_steady` per-token `T64BENCH,E2E_STAGES` records in each capture. This includes the manually timed FFN CPU epilogue/SwiGLU chunks. Tick stage work comes from the registered p5 calibration through `scale_dense_calibration` at the matching width. The overlap schedule moves `S_EPI` and `S_ACT` into seven chunks while preserving their stage totals.

The CPU-only stage set is `act`, `afin`, `aquant`, `asoft`, `embed`, `epilogue`, `kvstore`, `norm`, `quant`, and `rope`. RSP-bound `gemv`, `head`, `akey`, and `aval` stages are excluded, as are PI and other non-stage work, per the registration. Values below are residuals after averaging four timed tokens in each physical run; all numbers are retained to 9 decimal places.

| CPU stage | 1344 r1 | 1344 r2 | mean | 1024 r1 | 1024 r2 | mean | 1088 r1 | 1088 r2 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| act | +0.100069333 | -0.116901333 | -0.008416000 | -1.817925333 | -1.873754667 | -1.845840000 | +0.363882667 | +0.040965333 | +0.202424000 |
| afin | +0.123370667 | +0.068789333 | +0.096080000 | +0.257488000 | +0.235194667 | +0.246341333 | +0.275312000 | +0.246064000 | +0.260688000 |
| aquant | +0.184378667 | +0.165344000 | +0.174861333 | +0.309493333 | +0.250848000 | +0.280170667 | +0.178421333 | +0.131477333 | +0.154949333 |
| asoft | +1.456218667 | +1.067797333 | +1.262008000 | +0.882464000 | +0.525429333 | +0.703946667 | +0.974346667 | +0.652592000 | +0.813469333 |
| embed | +0.164645333 | +0.126485333 | +0.145565333 | +0.338101333 | +0.302192000 | +0.320146667 | +0.753472000 | +0.700378667 | +0.726925333 |
| epilogue | +0.379978667 | +0.052330667 | +0.216154667 | -2.385216000 | -2.562960000 | -2.474088000 | -1.322480000 | -1.707050667 | -1.514765333 |
| kvstore | +0.024666667 | +0.009306667 | +0.016986667 | +0.144805333 | +0.127744000 | +0.136274667 | +0.198085333 | +0.167989333 | +0.183037333 |
| norm | +0.799690667 | +0.557530667 | +0.678610667 | +0.024586667 | -0.133557333 | -0.054485333 | +0.798096000 | +0.671045333 | +0.734570667 |
| quant | +0.272618667 | +0.013264000 | +0.142941333 | +1.703328000 | +1.661802667 | +1.682565333 | +2.718624000 | +2.510453333 | +2.614538667 |
| rope | +0.164949333 | +0.058437333 | +0.111693333 | +0.003813333 | -0.081376000 | -0.038781333 | +0.032736000 | -0.032666667 | +0.000034667 |
| **R(w)** | **+3.670586667** | **+2.002384000** | **+2.836485333** | **-0.539061333** | **-1.548437333** | **-1.043749333** | **+4.970496000** | **+3.381248000** | **+4.175872000** |

The registered models expected `R(1024)=-5.32 ms` (smooth) or `-7.82 ms` (step at 4 KiB), and `R(1088)=-2.81 ms` (smooth) or `-0.31 ms` (step). The measured stage sums miss both fixed envelopes: 1024 is +4.276251 ms from smooth and +6.776251 ms from step; 1088 is +6.985872 ms from smooth and +4.485872 ms from step. The fixed interpretation is **neither model explains the CPU-stage vector**.

For the four FFN-related CPU counters alone, measured / Tick stage sums are 181.494581 / 180.465291 ms at 1344, 150.369848 / 153.061696 ms at 1024, and 160.579163 / 158.542395 ms at 1088. Relative to the 1344 control, the measured 1024 drop is 3.721139 ms faster than Tick; the measured 1088 drop is 1.007477 ms slower than Tick. This pattern does not fit a common smooth or step explanation.

The separate strict trace CPU-busy means are 355.814488 ms (control), 320.304813 ms (1024), and 331.202675 ms (1088), against Tick 355.230357, 327.822475, and 333.304021 ms. Their residuals are +0.584131, -7.517661, and -2.101347 ms. These aggregate CPU-busy residuals do not equal the CPU-only stage sums above; for 1024 and 1088 the mismatch is over 6 ms. Since the registration prohibits assigning the difference to RSP/GEMV, PI, or non-CPU work, the aggregate cannot validate the 4 KiB attribution. Keep it as an open stage-accounting issue.

## Builds and physical sessions

Prediction provenance, builder and strict-runner hashes, commands, and manifest receipts are in the lane `build.log`. The corrected predictor registration commit and time are recorded there before any build. All builds used equal-length sibling output roots and the same options: `--builds g5l2 --engram real --pi-fast --text-pad 8192 --ffn N`.

| FFN | ROM SHA-256 | ROM bytes | manifest SHA-256 | builder RDRAM estimate |
|---:|---|---:|---|---:|
| 1344 control | `e4433bdf81ac565165dacd9113d24dcb4ff2e37af03f9fd044bfd610f5a6a361` | 16,564,224 | `3373f5591ea1fa6c7bc19a52e5508125fc661e44ec0d2c25d82ba09aaf638ab7` | 7,454,880 B |
| 1024 | `3df7ff8447911e29d63828358f3004a650b31a30099a63ab6d3415113d088e4e` | 14,090,240 | `a8f6455081f4c6f360aa4782b820779f66d8dc2c980446fca61b025ca3305f6a` | 6,711,840 B |
| 1088 | `66f51bee2f2f854cdd200f5894c84a1ca66658cc0441e1de1f5eec79ed896412` | 14,581,760 | `ffa46733e872fe8e8ec73bd45fe29e3e603b78da7258a90fb8e6d6f129184392` | 6,860,448 B |

| run | start (PDT) | ROM SHA-256 | strict verifier | p5_steady ms/token | steady ms | CPU busy ms/token | physical RDRAM high-water B | telemetry SHA-256 |
|---|---|---|---|---:|---:|---:|---:|---|
| ctrl_r1 | 12:06:37 AM | `e4433bdf81ac565165dacd9113d24dcb4ff2e37af03f9fd044bfd610f5a6a361` | passed, errors=0 | 823.075114667 | 822.874 | 357.160661333 | 8,126,704 | `7855d178887f0fd80a90b1fe90bb8b175972db8c7b8f2e4b5b071987561c22bf` |
| f1024_r1 | 12:14:17 AM | `3df7ff8447911e29d63828358f3004a650b31a30099a63ab6d3415113d088e4e` | passed, errors=0 | 712.235264000 | 712.660 | 321.359888000 | 7,377,888 | `90d35d647ae4f91b579848c0d7fb69cf815ce04401ca524eb6e9f049f039f4c5` |
| f1088_r1 | 12:20:51 AM | `66f51bee2f2f854cdd200f5894c84a1ca66658cc0441e1de1f5eec79ed896412` | passed, errors=0 | 739.104362667 | 738.667 | 332.493728000 | 7,527,648 | `a3a98839438e1d577fdb6b5590425b8ba8d8291ee8697661251a3f4ab740a0c1` |
| f1088_r2 | 12:27:40 AM | `66f51bee2f2f854cdd200f5894c84a1ca66658cc0441e1de1f5eec79ed896412` | passed, errors=0 | 735.552021333 | 735.348 | 329.911621333 | 7,527,648 | `61f287bf701b94b9dec4a6b393bc14eec63d66e595b21a24e00dbe094efeacad` |
| f1024_r2 | 12:34:28 AM | `3df7ff8447911e29d63828358f3004a650b31a30099a63ab6d3415113d088e4e` | passed, errors=0 | 709.587712000 | 709.703 | 319.249738667 | 7,377,888 | `940058e7975d5a1bdd3bc81fffec44a102080ea78db9f597c545fa3b9610d521` |
| ctrl_r2 | 12:41:04 AM | `e4433bdf81ac565165dacd9113d24dcb4ff2e37af03f9fd044bfd610f5a6a361` | passed, errors=0 | 819.485610667 | 819.373 | 354.468314667 | 8,126,704 | `abcbc1ba76564a020cb5c42b7884051b67c623d7f29abf1ce49bd565a49e55f4` |

Every successful receipt reports `status=completed`, `physical_upload_performed=true`, `physical_measurement_taken=true`, and terminal line `T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1`. Each strict report has `passed=true`, no errors, matching pinned modules, and SRAM state `DONE`, sequence 1. The adapted driver SHA-256 is `3d2fc516797c91e14f384c5d4061514df33e65a5ae6b23b3abcbb384b24c649d`; strict runner SHA-256 is `c598050ef5fb356e3548e29886c15e2e1c991c35a3722f853a305996a7e8f381`.

One setup failure is retained separately: `20261026T070247Z_ctrl_r1` stopped before target-ROM upload because the leased worktree lacked `sc64deployer`; it has no `strict.json` and is not a physical measurement. The canonical helper was added to the worktree as an ignored symlink, console responsiveness and park were verified with `scripts/sc64_console_reset.py`, and the six-run batch then completed. After the final session, `sc64_reserve.py status` reported `lock_holder=null` and no reservations; no physical reset was needed.

## RDRAM accounting and evidence

The physical 1344 control high-water is **8,126,704 B**, 529,224 B above the 7,597,480 B strict floorplan tier, despite the builder's analytic estimate of 7,454,880 B. Widths 1024 and 1088 measure 7,377,888 B and 7,527,648 B, respectively, below that tier by 219,592 B and 69,832 B. The strict capture verifier pass and the physical RDRAM tier are separate checks; do not treat the builder estimate as measured high-water.

The raw tree, including the setup failure, is retained under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_aprime/captures1024_1088` and remains in lane tmp at `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/console-runner/ffn1024_1088/cap`. The source and private copies each contain 146 files; `zhash -j 8 -r` inventories compare equal. Manifests are `cap.sha256.zhash` in lane tmp and `captures1024_1088.sha256.zhash` beside the private copy. Batch index and full runner output are `cap/captures/ffn1024_1088_batch_v1_physical.jsonl` and `cap/batch.log`.

This is one shape, one console, two repeats per width. It does not validate other group/loop geometries or establish a cache mechanism. The committed RDRAM timing sprint plan is `2026-10-25_rdram_timing_sprint_plan_v1.md` (commit `e16ff72bd08f0cf5e99a102349a221393224039a`); its first physical probe remains to be built and run after this width result is recorded.
