# Neural Dream v3: cadence and low-trigonometry background A/B

Date: 2026-10-20 PDT. Lane H, built from `5a744b0` alongside ongoing Tensor64 agents. **No new physical v3 measurements at the time of this pre-registered receipt.** This is source- and host-test evidence, not N64 FPS evidence.

## Current physical owner and admission

W7 lead owns the SC64 physical console through ROM B v3 s24; at 13:27 PDT s24 was actively running; at 13:28:49 PDT the final session ended with strict pass (24/24). Previous v3 s2-s23 reported pass in `/Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/batch_bv3.log`. A peer Herdr message was sent to `t64-codesign` requesting a slot *after* the full W7 queue and any priority follow-ups. This did not request preemption. The owner must explicitly release the SC64 lane before the visualizer's `--run --owner-released` mode is allowed. A free file lock between sessions is insufficient. All W7/Neural Composer/GEMV and model-training work remains unmodified.

## Controls and hypotheses, frozen before physical results

Earlier v1 physical CI8/CI4 and image NCA runs measured ~34–35 FPS, but **these do not qualify v3 performance**. v2 introduced separate `DREAM,PROFILE` CPU intervals and 12 isolated ROM variants. This increment adds:

- `DREAM_NCA_PERIOD=3|6` and `DREAM_TEX_PERIOD=3|6`: orthogonal compile-time controls. The neural step, animated indexed-texture surface update, and palette uploads are separate work stages. Changing only one cadence allows attribution of lost CPU time. `nca_period6`, `tex_period6` and `both_period6` preserve the 576-triangle sculpture, 24 background wedges, 320×240 resolution, selected learned weights and continuously cycling TLUT. A period of 6 is six display frames, **not a guaranteed 10-Hz update** until display throughput is independently measured.
- `DREAM_BG_FAST=1`: reversible angle-addition version of the neural kaleidoscope. Original per-wedge `cosf/sinf` calls become unit-circle lookup, four small phase arrays and four trig calls per frame. No texture, palette, mesh geometry, RDP triangle count or neural model changes. `bg_fast` and `bg_fast_2d` compare against matching full and 2D-only controls. Host angle-equivalence tests cover frames 0/1/37/128/8191 and all 24 wedge directions. Tiny floating-point differences are accepted, but physical appearance still needs inspection.
- `analyze_matrix.py`: offline-only verifier of completed physical batch `summary.json` and each mode's `*.verified.json`. It rejects missing validation and wrong ROM SHA, reports within-matrix CPU critical-path deltas and host-USB-observed FPS changes, explicitly labels single-session variance. It does **not** convert RSPQ submission or syncpoint waits into RSP/RDP/VI hardware utilization.

### Prediction table

| Variant | Expected change, to test | Failure mode or caveat |
|---|---|---|
| `nca_period6` | Less CPU neural work per frame | Lower neural temporal evolution rate; possible visual dullness |
| `tex_period6` | Fewer host texture writes; neural work unchanged | New neural states hidden for extra frames |
| `both_period6` | Sum of both CPU savings where measurable | Strongest neural cadence reduction, no aesthetic guarantee |
| `bg_fast` | Lower background CPU projection/time; same fill work | Only matters if CPU trigonometry is material |
| `bg_fast_2d` | Strongest isolation of 2D background CPU overhead | Does not guarantee greater delivered VI rate |

### Host verification

- `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ../../.venv/bin/python -m unittest -q test_dream.py test_image_nca.py`: 17 focused host tests PASS.
- `../../.venv/bin/python build_matrix.py --run`: 17 isolated native N64 ROMs compile successfully. Generated SHA256 manifest in ignored `build-matrix/manifest.json` is the authority for exact ROM bytes. Do not reuse historical hashes from v2 after changing header instrumentation.
- `run_matrix_physical.py --variants full,2d_only,nca_period6,tex_period6,both_period6,bg_fast,bg_fast_2d`: dry run requires no SC64. The physical batch needs explicit W7 release plus `--run --owner-released`.
- A separate offline fixture validates `analyze_matrix.py` rejects unverified physical modes. No host time data was mislabeled as physical measurement.

## Next steps after owner explicitly releases hardware

1. Run short 12–18 second independent `sc64_session` runs in an A/B/A-like order, protecting raw capture folders, starting with full/2D/3D/lowmesh controls, followed by NCA/texture cadence and fast-background variants.
2. Run `verify_profile.py` against every physical capture. If any crash, missing two 120-frame blocks, guest mismatch, or fresh owner contention: stop, preserve raw and leave console in safe state.
3. Analyze actual deltas with `analyze_matrix.py`, and prioritize the verified dominant CP0 interval. Repeat winners across separated time slots if their gains are small. RSPQ syncpoint and `rdpq_detach_wait` are blocking tails, not engine utilization. True video/VI accuracy remains unavailable without external capture hardware.
4. If geometry or trig dominates, retain tuned mesh/background configurations while leaving creative palette/texture controls intact. Avoid swapping to Tiny3D without proof.

No inference, GPU, tape, paid service, linked device settings, remote host, or other project source is altered.


## Hardware handoff follow-up

At 13:29 PDT, the lead's live Herdr transcript stated that W7 v3 24/24 passed and the console was free; a peer request for **explicit release to Neural Dream** was sent, and the visualizer did not start before that confirmation. The matrix runner's owner-process scan was also corrected: the parent script name `run_matrix_physical.py` matches a broad `run_.*_physical.py` regex, so the prior implementation would spuriously reject itself. The corrected scanner includes PID and excludes **only its own PID**; a test verifies that an external W7 process is still detected.
