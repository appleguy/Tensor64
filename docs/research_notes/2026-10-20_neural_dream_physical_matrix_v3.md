# Neural Dream Sculpture v3: real-N64 graphics matrix

**Physical measurement date:** 2026-10-20, 13:31–13:34 PDT. **Evidence:** original Nintendo 64 with Expansion Pak + SC64, short independent guarded sessions (not Ares, not host simulation). **Code basis:** v3 Neural Dream commits `7b7b02d` and `aadf589` plus the captured matrix ROMs, with exact full ROM SHA-256 retained privately. **Console owner:** W7 lead completed ROM B v3 24/24 strict passes, explicitly released the SC64 lane in `docs/research_notes/2026-10-19_codesign_lead_cursor.md` line 762; after the visualizer batch the lane was handed back via Herdr. No unrelated agent, GPU, tape or inference process was stopped.

## Exact private provenance

`/Volumes/NVM/Tensor64-Private/working/neural-dream-physical-v3-20261020T203107Z/` contains immutable-by-process original data:

- `matrix_input.json`: isolated native ROM build flags and SHA-256 per variant.
- `<variant>/upload.log`, `<variant>/usb_log.txt`, `<variant>/meta.json`: independent SC64 guest upload, CPU timer / USB logging, AUX teardown status and ROM identity.
- `<variant>.launcher.log` and `<variant>.verified.json`: raw runner and strict offline verification, including exact model flags, monotonic 120-frame blocks and no logged crashes.
- `progress.json`, `summary.json` and `analysis_v1.json`: derived host read-only comparisons. `summary.json.complete=false` is **intentional factual status**, not 12/12 qualification.
- All 11 completed modes have capture status `captured`, >=2 120-frame telemetry blocks, verified hashes/metadata and no reported crash. The guest session manager executed AUX reboot on teardown every run.
- **The final `bioluminescent` mode was never uploaded.** The process-level admission guard rejected the slot between sessions, stopping the batch with a traceback. The guard did not record the triggering PID or command; do not assert another agent preempted us. A transient process or false positive is possible. At 13:35 no SC64 hardware process or lock holder was present, and no additional upload was attempted without renewing the owner handoff.

## Physical-console benchmark results

All FPS values are **host USB 120-frame marker pacing**, not independent VI output cadence or HDMI capture. All elapsed phase figures are means of device CP0 intervals over short runs. Single sessions per mode, no confidence intervals or visual-video evidence; consider the small (<=~1%) differences inconclusive. Values in milliseconds per rendered frame.

| Variant | Observed FPS | Neural+texture | Palette+CPU mesh | RDPQ record interval | Frame interval | ROM SHA prefix |
|---|---:|---:|---:|---:|---:|---|
| `full` (576 tris + neural 2D bg) | **33.81** | 8.99 | 2.63 | 18.14 | 29.78 | `7e5b15662acd` |
| `2d_only` (neural kaleidoscope) | **59.83** | 9.25 | 0.40 | 1.56 | 16.68 | `4f7cb868fcbe` |
| `3d_only` (576 tris, no BG) | **32.00** | 8.95 | 2.60 | 19.84 | 31.43 | `2162d4efd59d` |
| `lowmesh` (256 tris + BG) | **46.78** | 8.98 | 1.35 | 8.97 | 21.49 | `1fc3fcc11761` |
| `nca_frozen` | **43.60** | 0.28 | 2.60 | 20.24 | 23.14 | `dac57d9502d7` |
| `palette_static` (TLUT still uploaded) | **33.81** | 8.99 | 2.62 | 18.14 | 29.78 | `4b085b66bb58` |
| `fenced` (`rdpq_detach_wait`) | **33.63** | 8.93 | 2.53 | 17.97 | 30.11 | `819c8632c299` |
| `staged_fence` (RSP syncpoint + RDP) | **33.60** | 8.93 | 2.52 | 17.99 | 30.12 | `e59ca5ae7a84` |
| `coral64` (CI4 bilinear 64×64, different neural family) | **32.41** | 10.59 | 2.23 | 18.24 | 31.10 | `0e370cd1a82e` |
| `caustic_full` | **33.97** | 8.98 | 2.62 | 18.03 | 29.66 | `6978f1e0c8a5` |
| `ultraviolet` | **34.01** | 8.99 | 2.44 | 18.16 | 29.62 | `cc081c7ed746` |

## Interpretation

1. **2D neural graphics at ~60 FPS on physical N64 have now been demonstrated.** There is still no authoritative external VI/HDMI capture. The 2D-only framebuffer acquisition wait averaged ~5.45 ms (consistent with a buffer/cadence limit near refresh), while RDPQ recording averaged ~1.56 ms.
2. **The 3D mesh is the principal performance constraint in the combined 576-triangle scene.** Removing the whole 2D background does not improve speed (32.00 versus 33.81 FPS). Reducing only the 3D mesh tessellation to 256 triangles improves FPS **38.36%** and drops the RDPQ interval by ~9.16 ms; an unreplicated but unusually large directional signal. CPU mesh preparation falls by ~1.27 ms. This justifies next-phase Tiny3D/RSP geometry experimentation, but the fixed-triangle RDP fill and command path still need distinction.
3. **Neural inference is a secondary important constraint.** Disabling recurrent updates (but still uploading the texture at the same rate) reduces the model+texture interval by ~8.71 ms and improves FPS from 33.81 to 43.60. A 6-frame neural cadence remains unmeasured but is now an isolated compiled control.
4. **Changing palette colors every frame is essentially free here** within short-run resolution: static color input = 33.81 FPS, exactly the normal palette-cycle FPS. Both versions still upload the TLUT each frame. This does **not** prove eliminating TLUT uploads has zero cost.
5. **Fence tails are small and throughput barely differs:** blocking RDP completion FPS 33.63; adding RSP syncpoint 33.60. The staged run reports ~69.67 microseconds per frame waiting on RSP syncpoint, plus ~589.67 microseconds on the RDP completion path (compared with ~668 us on the single fence). These are **blocking critical-path tails**, not independent total RSP/RDP service times or utilization.
6. **Visual fidelity and frame time remain competing constraints:** 64×64 CI4 upscaled coral is slower (32.41 FPS) and changes both learned target family and texture format/size, so this is not an isolated image-resolution measurement. The caustic and ultraviolet styles, with identical geometry and format, have within-noise FPS differences. Actual perceived visual quality needs HDMI capture and aesthetic review.
7. **Do not claim a sustained 60-FPS combined 3D scene.** 256 triangles ~47 FPS is a strong physical performance/beauty candidate, but its visual tessellation quality is not yet externally judged. The 2D-only mode is the qualified ~60-FPS option.

## Policy and next bounded increment

- The 5-minute console slot was explicitly released and has now been returned to W7/co-design. Do **not** run the remaining `bioluminescent` variant, cadence-6 or fast-bg ROMs without fresh ownership permission.
- The batch admission guard has been refined after the stop: classify live process *executables* rather than broadly grepping narrative command lines; preserve PID/command in future stop reasons; unit tests protect against treating an idle Claude prompt containing `run_w7_overlap...` as hardware ownership. The original unclassified stop remains unchanged in its raw traceback.
- Choose between (A) a 2D-first ~60-FPS screensaver, or (B) a combined 256-triangle ~47-FPS neural sculpture while targeting more detail through geometry-aware RSP/Tiny3D submission. Lower neural cadence and 2D trig reduction should be measured in separate controlled runs, then visually vetted; do not alter production defaults solely based on unreviewed artistic tradeoffs.
- If the geometry submission interval remains dominant after matched lowmesh tests, build Tiny3D control using pinned compatible libdragon SDK and independent build directory. Keep the exact NCA/CI texture/TLUT and geometry triangle budget stable for an apples-to-apples comparison. For VI truth, obtain actual external video capture hardware.

**Evidence category boundaries:** MEASURED-PHYS N64 CP0 + USB timestamp; HOST-NUMERICAL-NCA quality; HOST-COMPILED-ROM; no simulator or Ares results promoted to physical truth; no external HDMI/audio capture.
