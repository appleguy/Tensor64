# RSP INT4 multi-position probe result

**Status: INCOMPLETE.** The physical console produced no guest samples, and the Ares attempt did not reach the functional check. No M=1/2/4/8 cost or Tick residual is available.

## Outcome

- **PHYS:** zero accepted `T64MP` samples. Four locked captures contain only the host debug-listener startup line; the corrected probe and known-good stopwatch control emitted no guest markers. These are failed-run records, not timing data.
- **EMU:** no functional-equivalence result. The attempted Ares v148 launch selected Vulkan/paraLLEl-RDP and was aborted before probe samples. `Video/Driver=None` controls the display driver, not N64 RDP acceleration. Upstream Ares source maps the separate “Enable GPU acceleration” option to `vulkan.enable`; its enabled branch constructs the Vulkan device, while the disabled branch reports no RDP rendering support ([system.cpp](https://github.com/ares-emulator/ares/blob/master/ares/n64/system/system.cpp), [vulkan.cpp](https://github.com/ares-emulator/ares/blob/master/ares/n64/vulkan/vulkan.cpp)).
- **EMU configuration gap:** read-only v148 `--dump-all-settings` exposed no GPU-acceleration key. Four `--setting` candidates—`Video/EnableGPUAcceleration`, `Nintendo64/EnableGPUAcceleration`, and both exact-label variants containing spaces—returned `Invalid setting` without loading a ROM. An Ares maintainer states that newer N64 builds require Vulkan and that the video-driver setting does not affect core rendering ([ares issue #1546](https://github.com/ares-emulator/ares/issues/1546)). There is no verified safe CPU-only invocation yet.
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

Raw captures are private and remain outside Git at `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/`. Its `README.md` records ROM identities and outcomes; `SHA256SUMS` verifies all four captures. The pre-fix probe ROM bypassed the SDK RSP packer; the later corrected ROM still produced no guest lines. The reset utility identified the cart, but its AUX reboot timed out and a subsequent locked stopwatch run also produced no guest output. Cart identification alone does not prove that the N64 guest booted.

The aborted Ares log is retained at `benchmarks/n64/rsp_multipos_i4_probe/ares_run.log`. Do not treat it as EMU equivalence evidence.

## Resume conditions

1. Wait for the owner to physically reset or power-cycle the N64/SC64. No further console I/O is justified before that reset.
2. Under the SC64 session lock, first verify the existing stopwatch ROM emits its guest start and completion markers. If it does, run the corrected probe to a new, non-overwriting capture path and pass the strict analyzer before reporting PHYS values or residuals.
3. Complete the required M=1 reference equivalence check in Ares only after finding a pre-run method that confirms the N64 Vulkan path is disabled. Do not retry the current launcher or guess a setting path under the no-GPU lane restriction.

Until these conditions are met, the lane remains blocked and the task's completion receipt must not be sent.
