# Neural Life V24: visible progressive fallback and persistent status

**Owner request (2026-10-22):** "It’s blank but no signal. I’d prefer if it always displayed at least something if the memory is available for a minimal status display."

## Investigation and scope

V23 computed successfully on the original N64 with SC64 and reported 512x480 interlaced USB telemetry, but no optical TV capture was collected and the owner reports **No Signal**. The output adapter may not accept 480i; alternatively another ROM may have replaced Neural Life. Strict RSP numerical PASS and frame counters do **not** prove a visible TV image.

As of the last check, t64-codesign holds the SC64 lock/reservation for X5 v6 physical tests, and a bounded release request was queued. Do not preempt or reset that run. V24 has not yet been physically tested.

**Scope limitation:** a status screen cannot overcome unsupported VI timing, lost analog sync, a powered-off console or a replacement ROM. Every ROM must implement its own boot/status path; shared console RDRAM does not imply a persistent cross-ROM overlay.

## Implemented, standalone V24

- Select reliable 256x240 **progressive** VI, rather than previously unverified 512x480 interlaced output. V16 previously displayed visibly in 256x240.
- Optional compile flag LIFE_STATUS_ENABLE=1 adds life_status.h: a no-heap, CPU-only 5x7 font and a narrow color status overlay in the existing RGB5551 framebuffer, without a second framebuffer or depth buffer.
- Immediately after display initialization and before RSP/model computation, draw a navy **NEURAL LIFE / VIDEO STARTING** boot page with three tiny RGB reference markers. Flush KSEG0 framebuffer cache to RDRAM, display_show, and reacquire the framebuffer correctly via display_get before running the simulator.
- The art runs on the same framebuffer; a 13-line top header displays **LIFE V24 256P LIVE** and six-digit frame heartbeat, repainted when the top simulation band changes or every 24 iterations. Paused mode says PAUSED. On RSP failure, a persistent red **LIFE V24 RSP ERROR** appears while USB diagnostics remain available. If simulation stalls, the VI retains the last already-displayed page, assuming video sync remains active.
- The header uses 13x256x2=6,656 bytes **of existing display pixels**, not an allocation. Glyph patterns cost only a few hundred bytes. No RSP tasks or RDP needed to draw text.
- Preserve V23's eight-lane RSP cellular update, optimized routed-only INT8 quantization, and controller living brush. Native state deliberately falls from 512x240 (122,880) to **256x240 (61,440 cells)** to match the reliable output mode, with ten 24-row update bands.

## Validation and release gate

- **24 host tests pass**, including compiled-native boot, status heartbeat, error text and framebuffer canaries.
- Checked Ares ROM SHA-256: bdda472c05d0972b0b3936aafd4e985bbba1a83af70aed153c61ae1fb6093f43. Advanced to display iteration 672 at 256x240 in 12 seconds, with two exact 61,440-cell RSP/CPU generations and zero errors, crashes or invalid cache operations. Raw evidence: /Volumes/NVM/Tensor64-Private/working/neural-life-v24-status-ares-20261022/
- Production Ares ROM SHA-256: a5faaeca101518743f7e95a2fe89866f058e57649c79baed33d4b54bc7192034. Advanced to display iteration 504 at 256x240 in nine seconds, with no logged guest errors. Raw evidence: /Volumes/NVM/Tensor64-Private/working/neural-life-v24-status-art-ares-20261022/
- The physical runner run_v24_recovery_physical.py is dry-run/hash checked. Once SC64 is released, it checks ROM hashes, reserves lock, uploads the exact RSP-validated build, captures checked USB, then uploads the art build, records performance, and leaves the art on-screen while releasing the lock. Capture folder: /Volumes/NVM/Tensor64-Private/working/neural-life-v24-recovery-256p-physical-20261022/
- **Pending**: actual physical upload and human optical verification. Never claim that the TV displays V24 based only on Ares or USB results.

## Next observed acceptance

After console release, the owner should confirm that the progressive boot banner and LIVE label are *visibly present* through the analog-to-TV chain, the image is evolving, the controller responds, and there is no No Signal warning. If progressive 256p also produces No Signal, use CPU-only video test bars and investigate the cable/video adapter/input separately. Status text cannot exist outside a valid video sync.

Design guideline for future Neural Life builds: initialize a universally compatible VI preset and a tiny boot/status screen before computational subsystems; never use full screen blanking as the default error or waiting state. Keep the overlay narrow and nonintrusive to evolving visuals.
