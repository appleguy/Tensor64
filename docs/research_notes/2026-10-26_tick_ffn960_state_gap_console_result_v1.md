# Tick FFN960 state-gap cache-index probe: physical result ({{d}})

## Verdict

**All four registered physical runs passed strict verification. The paired 4 KiB versus 8 KiB contrast is repeatable: the 4 KiB arm used 2.316 ms/token more strict CPU busy and 2.528 ms/token more `p5_steady` trace wall time. Activation stage windows rose by 3.032 ms/token and GEMV windows by 0.543 ms/token. However, the registered support row is not met against the zero-gap reference: 4 KiB did not move the registered CPU-busy residual upward by more than 2 ms, while 8 KiB is 2.347 ms below the reference. Treat this as a repeatable in-batch layout contrast with an unresolved zero-gap cross-check, not as validation of a portable cache-miss cost.**

## Registration and build provenance

The predictor registered this probe in `2026-10-26_tick_ffn960_state_gap_probe_registered_v1.md`, commit `a0bcbdb22db54587d5c03b64406730b0877b4e1d` (12:51 AM PDT), before either ROM was built. The predictor's build proof is commit `dfd4b14dcd15ab34dc6f45392208c88c309e8203` (12:56 AM PDT). The probe holds G5 × 2 layers × R2, F960, real Engram, fast PI, and `p5_steady` fixed; it changes only the unused gap between `gate[E_F]` and `up[E_F]`.

| State gap | ROM SHA-256 | Bytes | Manifest SHA-256 |
|---:|---|---:|---|
| 4,096 B | `58bac3a58594e674b8f4c991c539ca783dd4295538a2e647d6dbc423256926e6` | 13,582,336 | `92984d247a8868e69097f7f863abd988a0b6a694c3aec666a4372e1542d547f` |
| 8,192 B | `98a3f158f39b92ca1a3cbee9bda64e9a8bb2a975e7b833f126b729b001afdf20` | 13,582,336 | `7aabf8e242ad6fcc710418a3e9fd3be58e917013ea3f3ef91b4e38122b5f593b` |

Both manifests, ROMs, and their compiled paths were checked before upload. The runner script SHA-256 is `c598050ef5fb356e3548e29886c15e2e1c991c35a3722f853a305996a7e8f381`. Each strict report pins repository commit `9b9829a22837e8800842cd0fe10e30b7be0416f2`.

## Physical results

The registered order was run exactly: 4,096, 8,192, 8,192, 4,096. Every capture has `strict.json` with `passed=true`, `errors=[]`, matching ROM hash and pin, and terminal `T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1`.

| Run | Strict CPU busy ms/token | CPU residual vs SIM-TICK 322.340853 | `p5_steady` trace-wall ms/token | All-stage window sum ms/token |
|---|---:|---:|---:|---:|
| 4,096 r1 | 314.492864 | −7.847989 | 692.287723 | 677.488757 |
| 8,192 r1 | 312.192384 | −10.148469 | 689.766891 | 675.398976 |
| 8,192 r2 | 312.162635 | −10.178219 | 689.753173 | 675.397707 |
| 4,096 r2 | 314.494400 | −7.846453 | 692.287947 | 677.481552 |
| **4,096 mean** | **314.493632** | **−7.847221** | **692.287835** | **677.485155** |
| **8,192 mean** | **312.177509** | **−10.163344** | **689.760032** | **675.398342** |
| **4,096 minus 8,192** | **+2.316123** | **+2.316123** | **+2.527803** | **+2.086813** |

The zero-gap physical control is the two strict F960 captures `20261025T190748Z_f960_r1` and `20261025T191409Z_f960_r2`: mean strict CPU busy is 314.524661 ms/token and mean residual against the same SIM-TICK value is −7.816192 ms/token (the registered `R(0) ≈ −7.82`). Thus `R(4 KiB) − R(0) = −0.031029 ms`; `R(8 KiB) − R(0) = −2.347152 ms`. The preregistered first row requires 8 KiB within ±2 ms of zero gap and 4 KiB upward by more than 2 ms, so it is not satisfied. The 4 KiB versus 8 KiB in-batch contrast is consistent with the predicted direction, but the zero-gap cross-check prevents a support claim. The other registered outcome rows also do not describe this combination; preserve it as unresolved rather than fitting a miss penalty.

The CPU-busy residual is not the sum of the named stage windows. A later audit, `2026-10-26_tick_cpu_stage_residual_refit_v1.md` (predictor commit `d0d029dd`), identified this mismatch for the original zero-gap endpoint. Accordingly, this note reports strict CPU busy and event-trace stage windows separately. For trace wall, the frozen helper's rule is the mean of `TOKEN_BEG` periods 1 and 2. Stage-window durations are parsed from `STAGE_BEG/END` ticks at 46.875 MHz and averaged over the four timed tokens. These spans can include waits and are not exclusive CPU work.

| Stage window | 4,096 mean ms/token | 8,192 mean ms/token | Difference |
|---|---:|---:|---:|
| act | 55.193936 | 52.162357 | +3.031579 |
| afin | 3.317299 | 3.417288 | −0.099989 |
| akey | 21.891813 | 22.061192 | −0.169379 |
| aquant | 14.114667 | 13.657085 | +0.457581 |
| asoft | 80.175408 | 81.045163 | −0.869755 |
| aval | 18.175555 | 18.063995 | +0.111560 |
| embed | 3.151461 | 3.271000 | −0.119539 |
| epilogue | 24.282867 | 25.231005 | −0.948139 |
| gemv | 344.943427 | 344.400784 | +0.542643 |
| head | 34.301389 | 34.303872 | −0.002483 |
| kvstore | 3.211928 | 3.079067 | +0.132861 |
| norm | 35.868131 | 35.636496 | +0.231635 |
| quant | 30.185947 | 30.644747 | −0.458800 |
| rope | 8.671328 | 8.424291 | +0.247037 |

Per-layout repeats are tight for CPU busy (4 KiB range 0.001536 ms/token; 8 KiB range 0.029749 ms/token) and trace wall (0.000224 and 0.013717 ms/token, respectively). This is evidence for a stable within-batch contrast, not a general cache timing law. Tick assigns identical timing to all three layouts and its event profile predicts more fills for 4 KiB; the physical run does not calibrate those simulated fills to a portable millisecond cost.

## Raw evidence and console state

Raw captures remain outside Git at `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_aprime/state_gap_20261026/` and matching copies at `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/console-runner/ffn960_state_gap/`. Per-capture `zhash` inventories were generated for both trees and compared equal. `run_plan.md` in each tree records registration/build provenance, ROM hashes, exact run order, and strict results. The generic telemetry extractor reported `telemetry_payload=invalid (extractor exit 2)` in capture logs; the independent strict verifier passed for every run, and the scoring above uses the preserved strict reports and `p5_steady.csv` traces.

Every SC64 session used the lock and parked the console on exit. After the final run there was no runner process, lock holder, or reservation. No physical reset was required.

## Limits and next action

This is one F960 shape, one console, two repeats per nonzero gap, and one fast-PI case. Static cache-index overlap is a model signature, not a measured dynamic replacement count. The two layout ROMs pass strict functional verification, but only timing differs in this registered comparison; no generalization to other widths, addresses, cache histories, or other systems is justified. Keep the predictor's registration unchanged. Use the mixed result to choose the next probe only after the RDRAM read-only inventory diagnostic and the scheduled neural-composer request are safely recorded.
