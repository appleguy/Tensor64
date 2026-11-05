# V17 two-band against accepted V16

**Recommendation: show V17 to the owner in the prepared bounded session. Keep V16 as the accepted build.** V17 adds visible intrinsic texture inside moving macro membranes, preserves the version glyph, responds to every scripted control, and shows no sampled single-pixel cell-boundary seams. The narrow-support metric below does **not** establish superior tendrils: V17's phase cohorts are less thin and have smaller resolution-normalized connected components. Visual preference and physical cadence remain for the later viewing session.

The accepted V16 ROM was rebuilt byte-identically before and after the experiment. All changes in this issue are confined to this experiment directory; production source and ROM paths were not edited. The physical plan in [owner_choice.json](owner_choice.json) is **prepared, not run**.

## Evidence and viewing

Both movies are 72 seconds, H.264 MP4 at 10 fps. **Left is V16; right is V17**, using the same default seed. Each pane preserves its on-screen version glyph. Private viewing copies are 1024×480 with nearest-neighbor enlargement. Paperclip attachments are 512×240 native-resolution copies generated directly from the same framebuffer packets, fitting its 10 MB limit. Neither applies blur or adds a diagnostic bar; H.264 encoding is lossy.

Private evidence root: `/Volumes/NVM/Tensor64-Private/working/t31-pair-v17-v16/`.

| Movie | Path relative to evidence root | Clock |
| --- | --- | --- |
| Native host render | `experiment/host-side-by-side.mp4` | 100 ms reference simulation frames, paced to wall time |
| Ares framebuffer capture — **EMULATOR** | `experiment/ares-side-by-side.mp4` | Host receipt time; most recent complete framebuffer held between samples |

Attachment copies add `-native` before `.mp4` in the same directory.

[Native host video, 72 seconds](https://mac.local/api/attachments/a587805e-4e31-4ce9-8f85-979ca686f279/content) · [Ares framebuffer video, 72 seconds — EMULATOR](https://mac.local/api/attachments/5fe33317-0be7-4eeb-be7f-1ba275885ec8/content)

The Ares movie includes startup black until the first captured framebuffer. It contains framebuffer pixels read from the running guest, not a recreation using the host simulation. The guest checks every source pixel in each replicated cell before transmitting its color. Source captures target 5 Hz; movie frames hold the most recent capture. These are not full-rate video-output recordings.

`evidence_manifest.json` records file hashes and measured run durations. `summary.json`, `emulator_replay.json`, and `host-replay.txt` preserve the small numeric receipts alongside this report. Full raw logs, timestamped receipts, ROMs, screenshots, build logs, and independent emulator replay remain under the private root. The two movies, report, and session JSON are also registered as Paperclip deliverables on T-31.

## Paired design

The source snapshots are V16 `a0c07dfc` and V17 `f7f014d8`. The experiment uses the production simulation and rendering functions from those revisions. Scratch copies receive controller, state-metric, and framebuffer-capture hooks; these instrumented ROMs must never replace the accepted ROM or be used for the future physical session.

Both versions run default seed `0x41c6ce57` and alternate seed `17`. Both receive the following timeline on their modelled clock. Native time advances 100 ms per frame; Ares uses the guest tick counter at 46.875 MHz. A/B/Z receive an initial disturbance impulse and a one-second per-frame hold window. Controls act at the first frame at or after their target time. These hooks call the production cursor/disturbance/reset functions directly; they do not exercise the physical joypad input stack.

| Target seconds | Event | Observed response across all eight primary runs |
| ---: | --- | --- |
| 2 | D-pad right | Cursor x changes 16 → 17; macro state hash remains unchanged by pointing |
| 6 | A nutrient | Macro state hash changes immediately |
| 12 | B damage | Macro state hash changes immediately |
| 18 | Z heat | Macro state hash changes immediately |
| 24 | R family | Family changes 1 → 2; world reset changes macro state hash |
| 30 | START | World reset changes macro state hash |

All 48 events occurred. All 40 state-mutating events changed the immediate state hash; all eight pointing events moved the cursor. Maximum Ares lateness was 198 ms on the guest clock. The hashes establish an immediate state response, not a quantified long-term causal treatment effect. Original kernels determine the resulting evolution.

Each run has a **72-second host wall budget**. The four Ares variants ran concurrently on the 24-core Apple M2 Ultra. The four native variants were paced to the same budget and completed 720 reference frames. Their exact unpaced replay is a separate determinism check. Native code uses `-O3 -mcpu=apple-m2 -ffp-contract=off`; the Go orchestrator targets ARMv8.5. ROM code uses the installed VR4300-targeted toolchain. There was no WRX80, SC64, or console access.

Same seeds do not imply identical initial macro states across versions: V16 and V17 consume different numbers of RNG draws while initializing their differently sized fine grids. This experiment preserves that production behavior rather than changing either RNG contract. The native fixed-step reference also does not reproduce Ares guest timing; compare versions within each environment.

## Paired metrics

Macro occupancy is activator `a[1] > 0.16` on the shared 32×32 world. Colony count uses toroidal four-neighbor connectivity. Area turnover counts changed occupied cells between metric samples. Boundary motion counts changed boundary-mask cells; it is a discrete motion proxy, not a displacement in pixels. Rates divide by modelled simulation minutes and exclude intervals crossing R/START resets. The first sample contributes no turnover.

Intrinsic fine structure is measured on `micro_phase`, before rendering. A phase-cohort mask selects phase 0 or 1; **thin support** is the fraction of selected cells with at most two axial selected neighbors. This includes isolated points and is a narrow-support/filament proxy, not skeleton length. The largest connected component is reported as a percentage of the entire fine grid, correcting for V16's 64×48 versus V17's 128×120 resolution. These masks describe phase cohorts and should not be read as organism counts.

Native reference, means over 72 metric samples per variant:

| Metric | V16 default | V17 default | V16 seed 17 | V17 seed 17 |
| --- | ---: | ---: | ---: | ---: |
| Thin support, % | 54.05 | 33.02 | 70.71 | 30.92 |
| Largest fine component, % of grid | 7.25 | 2.92 | 5.49 | 4.06 |
| Macro colonies | 2.24 | 2.21 | 2.21 | 2.21 |
| Macro occupied cells | 223.13 | 229.57 | 219.21 | 222.46 |
| Area turnover, cells/simulated minute | 831.30 | 865.22 | 759.13 | 765.22 |
| Boundary motion, cells/simulated minute | 1506.09 | 1566.09 | 1415.65 | 1413.91 |

Ares, **capture-instrumented EMULATOR**. Equal host wall time permits different guest progress; V16 reached about 81 seconds and V17 about 87–88 seconds of modelled time. Means therefore cover different trajectory endpoints.

| Metric | V16 default | V17 default | V16 seed 17 | V17 seed 17 |
| --- | ---: | ---: | ---: | ---: |
| Metric samples | 78 | 80 | 78 | 81 |
| Thin support, % | 49.63 | 26.73 | 59.43 | 23.23 |
| Largest fine component, % of grid | 7.82 | 3.31 | 6.59 | 4.74 |
| Macro colonies | 2.13 | 1.93 | 2.12 | 1.93 |
| Macro occupied cells | 265.29 | 293.65 | 257.18 | 291.31 |
| Area turnover, cells/simulated minute | 963.46 | 1193.37 | 915.51 | 1043.24 |
| Boundary motion, cells/simulated minute | 1720.36 | 2166.16 | 1680.85 | 1962.34 |
| Frames/host second — EMULATOR | 11.06 | 13.69 | 11.09 | 13.81 |
| Macro updates/host second — EMULATOR | 3.69 | 4.56 | 3.70 | 4.60 |
| Full fine generations/host second — EMULATOR | 5.53 | 6.85 | 5.55 | 6.91 |
| Complete framebuffer samples | 259 | 321 | 260 | 323 |

Cadence is measured between the first and last metric receipts; macro scheduling is every third frame and a full fine generation every second frame. V16 retains its own 55 ms wait; V17 two-band retains wait 0. These are measured behavior comparisons, not an equal-work kernel benchmark. Metric computation and debug framebuffer transmission perturb execution, with different capture costs per grid. None of these rates is a production-ROM or physical-console performance claim.

## Seams and memory

All primary framebuffer samples had **zero pixel differences within each rendered texture cell**. This checks every pixel, including boundary rows/columns, and rules out a single-pixel cell-border overlay in the sampled frames. Visual inspection of host and Ares frames also found no diagnostic bars. It does not claim coverage of every uncaptured frame or prohibit intrinsic texture boundaries.

Production ELF allocation, excluding experiment instrumentation:

| Bytes | Accepted V16 | V17 two-band | V17 increase |
| --- | ---: | ---: | ---: |
| Text | 132248 | 133592 | 1344 |
| Data | 26972 | 27276 | 304 |
| BSS | 89104 | 170008 | 80904 |
| CI8 texture allocation | 3072 | 15360 | 12288 |
| One 256×240×16-bit framebuffer | 122880 | 122880 | 0 |
| BSS + texture + framebuffer | 215056 | 308248 | 93192 |

The BSS increase is **80,904 bytes = 79.01 KiB** (80.904 decimal kB); the earlier “about 80.9 KiB” label mixed units. The last row is a fixed RDRAM allocation lower bound, excluding stack and other heap allocations; it is not a measured high-water mark. There is no depth buffer. Experiment metric queues and packet logging add separate instrumentation cost and are excluded from this production comparison.

## V16 guard and reproducibility

Before and after rebuilds both reproduce accepted ROM alias **`5cf3adf7b396`** byte for byte. Full digest and evidence paths are in `evidence_manifest.json`. They use `LIFE_FINE_WORLD=0` and the V16 flag group in `rebuild_guard.sh`.

A current-source rebuild does not reproduce the accepted ROM because shared crash-recovery code has since changed. The successful guard pins the accepted source revision `a0c07dfc`. Its executable payload already matched; two historical debug filename bytes differed after the runtime directory rename. A debug-only compiler prefix map restores `/Volumes/NVM/AI Agent Runtime` from the current underscored path. This yields the original complete ROM digest without post-link patching. Guard outputs live in `guard-normalized/` (before) and `guard-after/` (after). The original production ROM remains unchanged.

Native replay reproduced each full raw guest-output log byte for byte for both seeds and versions. A second independent 72-second Ares run reproduced every guest field in the common EVENT/METRIC prefix: 83, 82, 84, and 80 records for V16 default, V16 seed 17, V17 default, and V17 seed 17. Host receipt times and wall-bound tail lengths are deliberately excluded from that determinism claim. Decoder checks reject missing rows and verify RGB5551 decoding and pixel replication; Go race tests, vet, and shell syntax checks passed.

**CPU-only correction:** an initial discarded Ares run initialized its hardcoded Vulkan backend despite `Video/Driver=None`. That was a scope error. The primary comparison and independent replay were rerun with the documented Granite library override pointing at `libSystem`, which lacks the Vulkan entry point. This fails the loader before Vulkan/MoltenVK initialization; the harness requires the “No RDP rendering support” receipt and rejects “Vulkan Enabled.” The art path writes its CPU framebuffer directly with RSP/RDP fine rendering disabled. Discarded initial evidence is retained in `initial-backend-discarded/` and is not used in these metrics or movies.

To reproduce, use the installed local toolchain and Ares with [REPRODUCE.md](REPRODUCE.md). No physical session is part of that recipe. The later 150-second production V17 plan, including LIFE/PROFILE telemetry, is fully specified in `owner_choice.json` and remains unrun.
