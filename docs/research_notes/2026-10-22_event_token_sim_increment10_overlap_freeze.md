# Event-SIM increment 10: CPU/RSP overlap held-out freeze and packed15 SD capacity

**Freeze provenance (no overlap-ROM capture read):** simulator opt-in overlap freeze committed as `ac3e16e543b857cb8cba09ffdf353aa79579b421` at **2026-10-22 15:30:02 PDT**, before the planned ~16:10 PDT physical overlap console run. Frozen JSON: `codesign/event_sim/frozen/heldout_overlap_g5l2_fast_v1_prediction.json`, SHA256 **`cb26f2f388597baf3ff09573c234d6fe85d8ac9e96cd658575cc0eded408670b`**. First six historical checksums byte-identical; seventh checksum appended and verified. This is **SIM forecast**, not MEASURED-PHYS for the overlap ROM. Build manifest read only: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_overlap/builds_ovl_v1/g5l2/manifest.json`, ROM SHA starts `c58671da`, fast PI and overlap both enabled, G5R2 F1344 real Engram, text pad 8192.

## Source-derived event schedule

The ROM's snapshot `benchmarks/n64/e2e_decoder_v1/x5v6_overlap.h` and `w7_pipe.h` govern the transformation. Attention **P1** issues keys K0, K1, then waits K(h), computes head h softmax on CPU, issues V(h), queues K(h+2), waits V(h−1); final V7 completion. **P2 FFN** enqueues 14 gate/up RSP commands in one FIFO, G0/U0 through G6/U6 for seven **192-row** chunks (F1344). CPU waits only for U(c), then executes calibrated epilogue and SwiGLU for chunk c while later RSP commands run. Down-projection quantization follows the seventh chunk's CPU completion. The existing PI weight-stream dependency schedule and SD policies are unchanged. `x5v6_trace.h` identifies source overlap event IDs 32–40. The SimPy engine retains **one RSP resource** and measures overlapped CPU/RSP spans independently; it does not simply subtract a constant from baseline wall time.

**Timing classes:** Existing real g5l2 pre-overlap B s1/s3/s4 durations. Key/value GEMV duration split across 8 heads, gate/up GEMV duration split across 7×192 rows, CPU attention stage work split over heads, FFN S_EPI/S_ACT stage work split over seven chunks. Per-command CPU submission overhead comes from prior RSP_SUBMIT CPU gaps. No measured x5v6 per-head/per-chunk post-split command costs existed at freeze. Ares **1.03502** factor is an upper sensitivity for extra command overhead, *not* added twice to nominal console-calibrated GEMV costs. Legacy W7 **MEASURED-PHYS** head+FFN combo saved **38.6 ms / 12 passes** (`docs/research_notes/2026-10-20_w7_overlap_results_v1.md`), a cross-architecture sanity check and envelope input only, not a wall-time adjustment.

## Locked paired SIM forecast and resource estimates

Both SIM and MEASURED-PHYS numbers are explicitly labeled. Period metric is TOKEN_BEG 1→2 and 2→3 average.

| Case | Overlap SIM wall [descriptive band], ms/token | fv3 control MEASURED-PHYS wall | Predicted delta vs fv3 MEASURED-PHYS |
|---|---:|---:|---:|
| `p5_steady` | **746.340 [680.919, 814.063]** | 821.880 | **−75.540** |
| `p5_sd8_hold_steady` | **761.032 [696.089, 828.349]** | 835.497 | **−74.465** |
| `p5_sd8_sched_steady` | **761.053 [696.131, 828.328]** | 835.549 | **−74.496** |

**SIM hold resource wall components per token** (resource intervals overlap and must NOT be added as a disjoint wall budget): CPU busy **367.805 ms**, RSP busy **471.587 ms**, PI busy **712.800 ms**, SD busy **6.740 ms**; exposed RSP wait **368.252 ms**, CPU/RSP concurrent **103.335 ms**, CPU work not concurrently on RSP **264.470 ms**, PI fence blocking **18.172 ms**. **SIM per-layer-pass average (20 passes/token):** CPU busy **18.390 ms**, RSP busy **23.579**, PI busy **35.640**, exposed RSP wait **18.413**, exposed CPU **13.224**, concurrent CPU/RSP **5.167**. The latter two are derived directly from the frozen per-token exposed/overlap spans divided by 20. Corresponding baseline p5 per-pass: CPU 18.170, RSP 23.382, PI 35.623, RSP wait 18.237, CPU exposed 13.026 ms.

**Band caveats:** six preexisting calibrated steady/hold traces across three B sessions, extra per-command cost between 1× and ares 1.03502, W7 legacy transfer discrepancy, up to **8.2% CPU-memory slowdown** and **2.3% PI slowdown** in concurrent triple-engine access from the W7 contention matrix, plus **1% unknown .text-layout effect**. These additive worst-case deviations deliberately allow significant error. The model has no direct x5v6 CPU/RSP+fast-PI RDRAM contention measurement, no per-head trace calibration and no independent overlap-ROM I-cache latency validation. **Band is a descriptive what-if envelope, not a calibrated confidence interval or likelihood.**

## Separate capacity-only packed15 option

`--engram-layout slot128|packed15`, default `slot128`. Original real-v2 console layout packs 4×128-byte slots into each 512-byte sector; new **ANALYTIC-only** packed15 uses fifteen 34-byte INT4 rows at byte stride 34, 510 occupied bytes/sector, retaining base LBA 8192 (4,194,304 B reserve). For the 12× proposed Engram row counts `--engram-rows 1179648,1966080` across orders 2 and 3, four heads each:

- **ANALYTIC packed15**: `4×ceil(1,179,648/15) + 4×ceil(1,966,080/15) = 838,864` sectors, table **429,498,368 B**, plus reserve **4,194,304 B**, card-required **433,692,672 B**, **FIT** within the 536,870,912-byte (512 MiB) limit; active traffic still eight sectors = **4,096 B/token**.
- **ANALYTIC slot128**: card-required **1,614,807,040 B**, **REFUSED** for exceeding 512 MiB.
- Tables have **805,306,368** Engram row parameters (ANALYTIC), distinct from the trunk. The same eight read operations and source timing class keep simulated wall ms/token unchanged, but the packed15 unaligned pointer extraction has **no measured CPU cost**; treating this extra arithmetic as negligible is an **ANALYTIC hypothesis**, not proof that a built packed15 ROM would have identical timing. Thus its timing evidence is **EXTRAPOLATED** while capacity stays **ANALYTIC-ONLY**. INT8 packed15 is refused because fifteen 66-byte rows cannot fit 512 bytes.

**Scope:** no overlap captures inspected, no console, no push, no WRX80, no writes outside the leased worktree and required atomic result. User release/physical score is the next acceptance gate.

STATUS: CONTINUE
