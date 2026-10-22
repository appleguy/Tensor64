# Neural Life V18: physical RSP microcode correctness and CPU/RSP performance

**2026-10-21. Status: standalone RSP microcode PASSED 16/16 on physical N64; integrated V18 CPU-vs-RSP graphics benchmark was also run on physical N64 under release #10. Both physical five-band variants completed without logged crashes; scalar RSP is 6.8% SLOWER end-to-end. V18 TV visibility/aesthetics remain unconfirmed by the owner; do not supersede V16.** V16 remains the physical owner-approved visual baseline. V17 128x120 remains the CPU-only RSP fallback. Physical console release #9 was explicitly granted by t64-codesign. A short exact-SHA numerical probe was run under the SC64 lock/reservation and auto-parked immediately after PASS; unrelated co-design code/ROMs were left untouched.

## What was implemented

- `rsp_fine.S`: real RSPQ overlay, **64x8 = 512 fine cells** per invocation. It computes all eight cyclic phase-neighbor comparisons, exact next phase, seeded nucleation, and persistent excitation/afterglow recurrence. It uses **RSP scalar ALU instructions**, not vector execution. The command descriptor contains **two physical DMA pointers / 8 bytes**. RSPQ DMAIn receives 1,824 bytes; DMAOut produces 1,024 bytes. No dummy markers or pretend RSP traffic.
- `rsp_fine.h`: explicitly specified input/output wire ABI, wrapped spatial halos and deterministic seed precompute, independent C tile oracle, and full-world pack/scatter. Existing `fine_world.h` remains authoritative for full-world numerical results.
- `rsp_fine.c`: RSPQ registration, bounded one-command-in-flight submit/wait, producer writeback, output writeback/invalidate **before** DMA, syncpoint completion, and consumer invalidate **after** DMA. A timeout fails closed rather than letting a hung RSP quietly corrupt or reuse staging buffers.
- `rsp_probe_main.c` + `rsp_probe.mk`: independent **real N64 guest numeric ROM**, using actual overlay microcode and SP DMA. 16 independent tiles with exact 1,024-byte phase+energy comparisons and per-case tick counters.
- `main.c`, opt-in `LIFE_RSP_FINE=1`: **V18** fine-world artist with the RSP step replacing CPU phase/energy evaluation. `LIFE_FINE_BANDS=5` divides 120 rows into five 24-row VI bands, each six RSP tiles. CPU pre-packs the *next* tile into a second staging buffer while the RSP executes the current tile; completion is joined before scatter. No extra full video framebuffer or RDPQ is introduced. The CPU continues macro NCA, texture generation and cached VI presentation.
- `LIFE_RSP_VALIDATE=1` opt-in integration guard: CPU-oracle compares **every phase and energy byte of every tile** in the first two complete fine-world generations. Logs `LIFE,RSP_CHECK` for each independent full 30-tile sweep. Disable for normal art performance comparison.
- The original `LIFE_RSP_FINE=0` CPU backend remains compiled, tested and selectable with the same 5-band cadence.

## DMEM and task contract

| Buffer | Bytes | Purpose |
| --- | ---: | --- |
| Input halo, 10 rows × 80 bytes (66 meaningful columns + padding) | 800 | Wrapped, immutable source phase neighborhood |
| Per-cell seed mask | 512 | CPU-computed activator and 32-bit generation-hash nucleation |
| Old excitation/energy | 512 | Each cell's previous afterglow state |
| New phase | 512 | RSP result, next 16-phase state |
| New excitation/energy | 512 | RSP result after neighbor-activated decay |
| **Total RSP DMEM BSS** | **2,848** | BSS only |

Compiled microcode ELF sections: **1,088 bytes text (IMEM), 552 bytes initialized data, 2,848 bytes BSS**. Initialized data + BSS = **3,400 bytes DMEM**, leaving roughly 696 bytes of the 4 KiB DMEM capacity (subject to linker/runtime layout checks). No 128x120 texture is staged in DMEM. Framebuffer: one **256x240x16 RGB5551**, 122,880 bytes in RDRAM. Each frame paints and writebacks only one **48-scanline / 24,576-byte** band. The physical bus benefit and potential mid-scan tearing remain unmeasured.

Per complete 128x120 fine generation: **30 × (1,824 B input + 1,024 B output) = 85,440 DMA payload bytes** between RDRAM and SP, not counting RSPQ command traffic and CPU packed input writes. CPU launch staging uses **two aligned 1,824-byte inputs and two aligned 1,024-byte outputs** (5,696 bytes total). The CPU constructs one packet while the preceding RSP task is running; it does not launch two overlapping RSP tasks, and waits before reusing outputs. CPU+RSP coexistence is verified in source and Ares, not in physical throughput.

Task dependencies:

1. CPU snapshot of current 32x32 macro chemistry at start of fine generation, preserves immutable old phase.
2. CPU packs 64x8 cell tile with one-cell wrapped halo, local seeds and old energy.
3. CPU cache writeback → RSPQ command + SP DMAIn → RSP scalar cellular kernel → SP DMAOut.
4. While RSP works, CPU packs the next tile into the **other staging buffer**.
5. CPU syncpoint check and invalidate RSP output, numerical check if enabled, scatter new phase/energy to RDRAM.
6. After all six tiles of band, CPU renders palette and VI bytes of that band and writes back its D-cache region. After all five bands, swap old/new phase grids. RSPQ remains owned by this demo; **do not try to run concurrent shared-ML RSP kernels without explicit scheduling arbitration**.

## First physical-console numerical result (release #9)

**MEASURED-PHYS numerical PASS, Oct 21 2026, 5:31 PM PDT.** The *real original N64 + Expansion Pak + SummerCart64* executed the standalone RSPQ overlay via SP DMA. All **16 of 16 distinct 64x8 tile cases** reported `errors=0`, exactly **16,384 output bytes checked**, followed by `LIFE_RSP,PASS`. No guest crash was logged. Per-case Count ticks (covering submission, DMA, kernel and wait) ranged **41,183–42,222**, mean **41,582.6875** and median **41,522.5**. These are **per-tile isolated end-to-end timings**, not a measured complete visualizer frame rate, not eight-lane SIMD and not direct proof of CPU/RSP overlap.

Physical ROM SHA-256: `0b28f59c0c991d808d89dac59584c63a2bd86056d389ee598d060c3ca02a4842`. It is the same numerically verified Ares probe, with a 3-second USB-attach grace before the cases. Full raw private receipt: `/Volumes/NVM/Tensor64-Private/working/neural-life-rsp-tile-v1-physical-20261021/`; `usb_log.txt` SHA-256 `c048de7d1cabd9d5593e4c1cac67bbdebd93cec475bb2858d96e4321fcfbecad`, `upload.log` SHA-256 `dce1553656f7a608e6802e57ec2b73e139d08f134947f1ed3f5aee3c3c9c9be0`. Capture `meta.json.status=captured`; UTC **2026-10-22 00:31:31.474** to **00:31:36.217**. The session broke immediately on the complete PASS marker, staged the pinned idle/park ROM and released the reservation. The numeric test's brief run **did not display Neural Life art** and provides no external TV-visibility evidence.

## Matched physical CPU-only vs scalar-RSP five-band results (release #10)

**MEASURED-PHYS, Oct 21 2026, 5:33–5:35 PM PDT.** Fresh explicit owner/co-design release #10 covered one CPU-only and one scalar-RSP V18 trial, nominal **40 seconds each**, identical 128x120 fine field, five 24-row bands, no intentional wait, one 256x240x16 framebuffer, same macro cadence (every 3 displayed iterations) and no numerical validation overhead. Both ran on the same original console and terminated with SC64 idle/park and an empty lock/reservation list. No reported guest crashes or failures. Each run was separately SHA-gated.

| Physical USB timestamp / guest profile | V18 CPU-only | V18 scalar RSP | Interpretation |
| --- | ---: | ---: | --- |
| Display iterations per second | **23.18133** | **21.61161** | RSP **6.77% slower** |
| Complete fine-world generations per second (display / 5) | 4.63627 | 4.32232 | **Full 128x120 generations**, not partial-band rate |
| Last guest display-iteration marker | 936 | 864 | Different progress at matched run duration |
| Last macro-model step | 312 | 288 | Macro update every third display iteration |
| Monotonic USB frame markers | 39 | 36 | First-to-last independent timestamp spans 39.342 s and 38.868 s |
| Median macro Count ticks / frame | 1,264,831 | 1,265,020 | Comparable macro computation |
| Median fine update Count ticks / frame | 149,088 | 280,551.5 | Current RSP submit/DMA/compute/join is **~1.88x** the CPU-only fine stage |
| Median texture Count ticks / frame | 295,938 | 295,966.5 | Essentially unchanged |
| Median VI paint/cache flush Count ticks / frame | 308,330 | 325,114.5 | Slightly more costly during RSP scheduling |
| Logged guest crash | 0 | 0 | Both bounded runs completed |
| Capture status | `captured` | `captured` | Does not mean human-confirmed TV picture |

- CPU ROM SHA-256 `d686ee4548fa71b7b5982f2f2d603e534188d8fcaf829ba7c9b3d151072845b9`, exact private receipt `/Volumes/NVM/Tensor64-Private/working/neural-life-v18-cpu-fiveband-physical-20261021/`, raw USB SHA-256 `747e27523ceea1f73b3f9a13e06b160f260302b3c647a232c595473a5f048353`.
- Scalar RSP ROM SHA-256 `20773e9e358aede0a9ef8a50e84d48bee770627b7175bab55bfcae27f11894e7`, receipt `/Volumes/NVM/Tensor64-Private/working/neural-life-v18-rsp-fiveband-physical-20261021/`, raw USB SHA-256 `390bc056f09c581a52112cfde0f46feddf05aefeedae5ee91ae251d7071cf944`.

**Do not promote this scalar RSP backend as faster.** The measured physical result agrees with the earlier Ares regression direction but is the first reliable speed comparison for this specific five-band workload. CPU/RSP packet preparation and computation overlap are in the source schedule, but the combined workload is slower. The art runs did **not** enable the expensive full-world CPU oracle and did **not** collect analog/HDMI images or an independent owner TV assessment; standalone RSP tile physical byte exactness and integrated two-generation Ares byte exactness remain separate evidence.

## Evidence and exact builds

1. **Host CPU oracle, 16/16 tests overall:** `test_rsp_fine.py` compares `life_rsp_pack_tile`, `life_rsp_ref_tile`, and `life_rsp_scatter_tile` against the original `fine_world.h` whole-world function for **16 generations × 30 tiles × 512 cells = 245,760 cells**, checking exact phase and energy. It is compiled with scalar instruction semantics on host. 15 prior tests also pass.
2. **Ares RSP probe (real RSP assembly + DMA): 16/16 cases, 0 errors.** Logged 512 phase + 512 energy outputs per case (16,384 checked output bytes). Private evidence `/Volumes/NVM/Tensor64-Private/working/neural-life-rsp-tile-v1-ares-20261021/`. Earlier prototype probe ROM SHA-256 `92ca08538a71603d1ee1a3c47c0ebb0ad940bb45f979c3aaeb5bd87d81c42214`. The **final physically run probe** inserted a startup USB-attach grace and has SHA `0b28f59c0c991d808d89dac59584c63a2bd86056d389ee598d060c3ca02a4842`, independently rerun 16/16 PASS in Ares.
3. **V18 integrated checked Ares: 2 full fine-world generations, 60 tiles, 30,720 cell positions, zero errors.** Guest logs `LIFE,RSP_CHECK,gen=0,tiles=30,cells=15360,errors=0` and matching gen=1. Advanced 456 guest render iterations, 152 macro steps in 12s host run, without RSP failure/crash. Raw `/Volumes/NVM/Tensor64-Private/working/neural-life-v18-rsp-full-oracle-ares-20261021/`. Exact ROM SHA-256 `dcf04811365cb409351e0ac20e0ec6066dfc5efe4699ef2f717a7994a254af80`.
4. **V18 unchecked artist smoke** with real RSP active, 576 guest frames over 14s, no crash; `/Volumes/NVM/Tensor64-Private/working/neural-life-v18-rsp-art-ares-20261021/`; SHA-256 `20773e9e358aede0a9ef8a50e84d48bee770627b7175bab55bfcae27f11894e7`.
5. **Matched Ares CPU vs RSP:** same fine-world 128x120, five 24-row bands, palette, macro cadence, no extra wait, identical `V18` cell badge and 12-second host window. CPU reached **528 frames** (176 macro steps), RSP **432 frames** (144 macro steps), no crashes. This is approximately **18% fewer frame iterations** with current scalar RSP in Ares and is **a regression, not a speedup**. CPU emulator average fine update counter ~172k ticks/frame, scalar RSP ~290k ticks/frame. Private evidence `/Volumes/NVM/Tensor64-Private/working/neural-life-v18-rsp-vs-cpu-ares-20261021/`. Exact CPU control SHA-256 `d686ee4548fa71b7b5982f2f2d603e534188d8fcaf829ba7c9b3d151072845b9`. These timings are Ares/host emulator measurements, **not physical hardware timings**, and don't yet settle CPU/RSP value on original N64.

**Rebuild provenance:** The accepted physical RSP art ROM SHA `20773e9e358aede0a9ef8a50e84d48bee770627b7175bab55bfcae27f11894e7` is retained with its private captured build. After adding the opt-in `LIFE_RSP_VALIDATE` source branch (disabled in normal art), a clean current-source V18 ROM rebuilt with the same effective runtime flags has SHA `5249d9ef7a93e48b9f775c30f11dbd1b305f3fd04c62bdfd0056818962346cfc` (`BUILD_DIR=build/rsp_fine_v18_final ROM_NAME=neural_life_rsp_fine_v18_final`). The **rebuild itself has only compile validation** and is not falsely labeled a physical ROM. The exact original binary and raw capture remain private; test those exact bytes when interpreting the 21.61-FPS result.

**Known test caveat:** The host multi-generation comparison exhibited optimization-sensitive failures under Apple Clang's default host auto-vectorization; `-O0`, sanitizers or `-O2 -fno-vectorize -fno-slp-vectorize` passed. The test explicitly uses scalar `-O2` C semantics as a conservative reference. Root cause of the auto-vectorized host harness discrepancy is **not independently resolved**. Guest/Ares RSP bit-exact results above use the live compiled N64 CPU oracle and do not depend on host Clang SIMD behavior. Before adopting a host-vectorized CPU baseline, resolve this discrepancy instead of assuming vector equivalence.

## Build commands

From `experiments/neural_life`, export `N64_INST=$HOME/.local/share/n64-toolchain` and prepend its `bin` directory to `PATH`.

```sh
# Independent RSP overlay correctness guest
make -f rsp_probe.mk -j3

# V18 real RSP cellular art (physically timed, not TV-owner-qualified)
make BUILD_DIR=build/rsp_fine_v18 ROM_NAME=neural_life_rsp_fine_v18 \
  LIFE_HIRES=1 LIFE_CPU_ART=1 LIFE_COMPACT_VIDEO=1 \
  LIFE_CPU_CACHED_FB=1 LIFE_MICRODOMAINS=1 LIFE_CLEAN_ART=1 \
  LIFE_SEPARATE_CADENCE=1 LIFE_MACRO_PERIOD=3 LIFE_MICRO_PERIOD=2 \
  LIFE_VERSION_TAG=18 LIFE_VERSION_CELLS=1 LIFE_FILAMENTS=0 \
  LIFE_FINE_WORLD=1 LIFE_RSP_FINE=1 LIFE_RSP_VALIDATE=0 \
  LIFE_FINE_BANDS=5 LIFE_WAIT_MS=0 LIFE_PROFILE=1 LIFE_CAPTURE_PIXELS=0

# Same art geometry, CPU-only fair control:
# change LIFE_RSP_FINE=0 with distinct BUILD_DIR/ROM_NAME.

# Oracle-checked RSP integration:
# change LIFE_RSP_VALIDATE=1 with distinct BUILD_DIR/ROM_NAME.

../../.venv/bin/python -m unittest -q \
  test_rsp_fine test_fine_world test_life test_visuals test_capture
```

## Further development: highest-value sequence

1. **RSP vectorize actual neighbor comparisons and recurrence** using 8x16-bit lanes, or another precisely specified packed-byte method. Do not claim a win from scalar RSP alone. Choose tile geometry to keep all input/seed/energy/output/scratch inside 4 KiB DMEM. A converted 16-bit packed design may require a different tile size or two-stage DMA. Use identical 16/16 tile guest and 2-generation integrated numerical contracts.
2. **Reduce DMA and queue overhead:** explore multiple tiles per RSPQ submission, tile packet reuse and double-buffered DMEM; bound the latency and avoid overwriting any tile staging memory while DMA is in flight. Measure individual CPU preparation, SP DMA, vector compute, syncpoint and paint/VI costs on the actual original N64 under a shared-owner release.
3. **Tune pipeline overlap** and compare CPU-only, scalar RSP, and vector RSP under frozen matched conditions (same 128x120 tissue, five bands, same full fine-world generations, palette, playback and controls). The RSP may contend for RDRAM bandwidth with CPU cached scanout and VI even if isolated microcode is faster.
4. **Preserve appearance and fallback:** no diagnostic stripes, no v15-style line artifacts, fixed `V18` tag, and no claim of owner TV acceptance before observing. V16 remains the rollback reference; v17 CPU stays available as the higher-resolution software fallback.
5. **Next HIL gate only with a new explicit lane release:** the isolated tile passed physically and both complete five-band variants are physically timed, but **the V18 full-world integrated numeric oracle has only passed in Ares**. For new vectorized code, rerun isolated byte-exact cases on the original N64, use `LIFE_RSP_VALIDATE=1` to verify whole generations if its overhead is acceptable, and separately obtain an owner TV observation. Always preserve raw evidence and auto-park. Do not disturb independent MoE/Composer/visualizer owners.

**Bottom line:** real RSP cellular computation and **physical** SP-DMA numerical correctness are established for the isolated 64x8 tile. Integrated V18 CPU/RSP graphics executed on actual hardware, but **lost 6.8% end-to-end** to the CPU-only five-band control. The optional V18 pipeline is oracle-checked in Ares. A physically verified **speedup**, true eight-lane vector kernel, LM coexistence and owner-verified visible V18 artwork are **not** established.
