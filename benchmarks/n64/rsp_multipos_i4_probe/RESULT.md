# RSP INT4 multi-position probe result

**Status: INCOMPLETE.** The physical console produced no guest samples, and the Ares attempt did not reach the functional check. No M=1/2/4/8 cost or Tick residual is available.

## Outcome

- **PHYS:** zero accepted `T64MP` samples. The four original locked captures contain only the host debug-listener startup line. After the owner-directed physical power-cycle, the known-good stopwatch control was uploaded under `sc64_session` (ROM SHA-256 `030cfcfb690b900835e65b0f7361a6240f57b8391633e12b220163a3f2dd5817`); SC64 preflight identified `SCv2`, but the USB log again contained only `[Debug]: Started`, with no guest `T64RSP,START` or `T64RSP,DONE`. Teardown reported that it parked the console. No multi-position probe was run. The follow-up raw log and hash are recorded under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/after-owner-power-cycle/`; this remains an infrastructure failure, not timing evidence.
- **EMU:** no functional-equivalence result. The attempted Ares v148 launch selected Vulkan/paraLLEl-RDP and was aborted before probe samples. `Video/Driver=None` controls the display driver, not N64 RDP acceleration. Upstream Ares source maps the separate “Enable GPU acceleration” option to `vulkan.enable`; its enabled branch constructs the Vulkan device, while the disabled branch reports no RDP rendering support ([system.cpp](https://github.com/ares-emulator/ares/blob/master/ares/n64/system/system.cpp), [vulkan.cpp](https://github.com/ares-emulator/ares/blob/master/ares/n64/vulkan/vulkan.cpp)).
- **EMU configuration gap:** read-only v148 `--dump-all-settings` exposed no GPU-acceleration key. Four `--setting` candidates—`Video/EnableGPUAcceleration`, `Nintendo64/EnableGPUAcceleration`, and both exact-label variants containing spaces—returned `Invalid setting` without loading a ROM. An Ares maintainer states that newer N64 builds require Vulkan and that the video-driver setting does not affect core rendering ([ares issue #1546](https://github.com/ares-emulator/ares/issues/1546)). There is no verified safe CPU-only invocation yet.
- **Equivalence path (owner direction):** do not use Ares under this lane's GPU limit. On a successful console boot, verify outputs against the serial M=1 reference and a host C golden computed in scratch, with checksums printed over USB. The control ROM failed before that comparison could run.
- **HOST/build:** the corrected ROM builds with the libdragon RSP microcode packer and retains the regular game entry point. Its ROM SHA-256 is `f1150dc0ed920077dbd4b753078c7d8a87fd008e2518708652b3fe10a64f10d3`; RSP text is 864 bytes. The candidate's DMEM regions fit within 4 KiB. Build success does not establish physical execution or correctness.

## Tick forecast and residuals

The **SIM-TICK / EXTRAPOLATED** values below are the preregistered forecast in `docs/research_notes/tick_multi_position_preregister_v1.md` (commit `b6e4367d`). The underlying **MEASURED-PHYS** anchor is the promoted 512×512 GEMV at 94,929 CP0 ticks; the 144–173 MMAC/s marginal-rate range is transferred from smaller activation-column measurements. The listed bands are arithmetic bounds, not confidence intervals. The transfer to this candidate is unvalidated.

| Positions M | SIM-TICK ticks/position | Arithmetic band | Accepted PHYS estimate, ticks/position | Residual vs point |
|---:|---:|---:|---:|---:|
| 1 | 94,929 | 91,701–113,778 | N/A | N/A |
| 2 | 85,865 | 81,365–99,556 | N/A | N/A |
| 4 | 81,332 | 76,197–92,444 | N/A | N/A |
| 8 | 79,066 | 73,613–88,889 | N/A | N/A |

Residual is defined as the accepted physical estimate minus the SIM-TICK point. The probe times a 32×64 (2,048 MAC) tile, while the forecast represents a 512×512 (262,144 MAC) stage. Any tile-to-stage comparison must state the 128× linear expansion as **ANALYTIC** and preserve the unvalidated scope bridge; no such conversion is possible without samples.

The intended timer is CPU CP0 Count wall around RSP launch/wait and the repeated tile body. Ucode loading and input/output transfers are outside the interval; DMA is not in the timed body. The result includes CPU launch/wait overhead and is not an RSP issue-cycle counter.

## Preserved evidence

Raw captures are private and remain outside Git at `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/`. Its `README.md` records the original four captures and `SHA256SUMS` verifies them. The separate `after-owner-power-cycle/` folder records the new failed control attempt, including its raw-log hash and completion-side file timestamp. The pre-fix probe ROM bypassed the SDK RSP packer; the later corrected ROM still produced no guest lines. The reset utility identified the cart, but its AUX reboot timed out; the owner-directed physical power-cycle was followed by a locked control run that again produced no guest output. Cart identification alone does not prove that the N64 guest booted.

The aborted Ares log is retained at `benchmarks/n64/rsp_multipos_i4_probe/ares_run.log`. Do not treat it as EMU equivalence evidence.

## Resume conditions

1. Wait for the owner to advise or perform the next physical recovery step. The owner-directed power-cycle did not restore guest USB output; no further console I/O is justified before owner direction.
2. After recovery, under the SC64 session lock, first verify that the existing stopwatch ROM emits both guest start and completion markers. If that passes, run the corrected multi-position probe to a new, non-overwriting capture path and pass the strict analyzer.
3. Verify console outputs against the serial M=1 reference and the host C golden computed in scratch, printing checksums over USB. Do not use Ares for this lane.
4. Report accepted PHYS costs and residuals against the committed Tick points only after the strict probe analysis passes.

Until these conditions are met, the lane remains blocked and the task's completion receipt must not be sent.
