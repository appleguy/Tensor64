# Neural Life V23: real-N64 480i visualizer and RSP numerical results

**2026-10-22 14:02–14:04 PDT. MEASURED-PHYS.** User explicitly requested a few optimizations and to display the latest visualizer on the original Nintendo 64. Work was performed from the private `feature/neural-life-v19-controls-resolution-vu` checkout, without modifying canonical Tensor64 or other agents. The prior X5 v6 console reservation ended, `neural-life` successfully reserved five minutes, and the SC64 session completed and released the shared hardware lock.

## Confirmed hardware computation and display progress

- Original Nintendo 64 with Expansion Pak and **SummerCart64 SCv2**. TV video output **not independently observed** by the assistant; user is physically at the console. The guest reported a **512×480 interlaced RGB5551 VI mode**. Biology is a **512×240 = 122,880-cell world**, with each biological cell painted into two scanlines. One 491,520-byte framebuffer, ten 24-row update bands, 64×8 RSPQ vector tile processing and concurrent CPU tile packet preparation. Label: **V23**. Standard controller living brush remains enabled.
- **Strict checked physical ROM**, SHA `59a7990a3b71457faa46931c72543ba4da310e5990638882dcff554a4f6d81e8`, reported both `LIFE,V20_CHECK,gen=0,tiles=240,cells=122880,errors=0` and `gen=1`. Thus **245,760 cell positions**, both phase and excitation, were byte-exact against the independent CPU tile oracle in real RSP/SP-DMA operation. No reported crash or RSP numerical failure.
- Checked-stage USB sample timestamps: **10** progression markers, frames 24→240 across **30.025 seconds**, **7.194 display iterations/s**, equivalent to **0.7194 full world generations/s** (ten bands/full generation). The numerical gate adds startup compute overhead, so do not use this as normal sustained art speed.
- **Production artist ROM** SHA `d792ef211749e052f7449a9c65f092a357287d338d377dd2e35e0e61181978b7`: **21** USB progression markers, frames 24→504 over **62.366 seconds**, **7.6965 display iterations/s**, **0.7697 full 122,880-cell generations/s**, **168 macro updates** by last marker, no crash/RSP failure. These are real USB wall-time timestamps and guest counters, not Ares results.
- The script explicitly left the **production V23 ROM running** after successful capture, using `sc64_session(...,teardown_reboot=False)`. Session ended **2026-10-22 21:04:03 UTC**, hardware lock released. At 14:04:46 PDT SC64 status was **lock_holder=null** with a `neural-life` owner-preview reservation expiring **14:06:58 PDT**. Other lanes may upload when that expires; do not promise permanent on-screen persistence. No hardware park was performed on success because the owner wanted to observe the art.
- User TV visual quality/480i compatibility **awaits human confirmation**. USB `width=512,height=480` is not optical evidence. If black after run, do not assume RSP numerical failure: prior console reset resolved another black-visual issue.

## Raw, independently retained evidence

`/Volumes/NVM/Tensor64-Private/working/neural-life-v23-physical-480i-20261022/`

- `checked/usb_log.txt`, SHA-256 `ce59054e1cf11a448be6d7cd992c3307c3623c273b3efa977c6fde9cee42758f`.
- `art/usb_log.txt`, SHA-256 `50312ba00607d1195d08532175870f6ed4c4c5fa6f220a6722dc9435bf4f83fe`.
- `checked/result.json`, `art/result.json`, per-ROM `upload.log`, top-level `meta.json` with `state=captured_left_running` and SC64 identity. No fabricated video/HDMI capture.
- Exact hardware execution procedure is in `run_v23_hardware_visible.py`. The runner SHA-validates both ROM bytes, checks canonical guard, acquires the SC64 lock with existing reservation, captures numerical and art telemetry, releases hardware after success, and parks on exception.

## What was optimized and measured

The selected production variant has `LIFE_SKIP_DEAD_QUANT=1`, moving unnecessary signed INT8 input quantization inside the neural-subset condition. It preserves Gray-Scott teacher updates for all cells and the unchanged input values and neural weights for routed cells. Original `LIFE_NEURAL_STRIDE=4`, so about three quarters of cells skip needless quantization. Other experiments were not promoted:

- In matched 12s Ares with identical 480i geometry, `control` produced 480 guest display iterations versus `macro` 504 (+5% host-window progression) and macro Count stage 4,770,122.5 → 4,681,479.5 per display iteration (1.86% lower). This Ares result is **not** the physical gain.
- Cached CPU CI8 texture access worsened paint performance in Ares; disabled in the production ROM. Algebraic integer-light interpolation passed 400,000 native C exactness trials but did not speed Ares; disabled. Additional `-O3` candidate matched Ares results and was **not selected**.
- The physical run measured absolute V23 performance, **not a matched physical control**. Therefore a real-N64 percentage speedup from the skip-quant change cannot yet be claimed. A future matched physical control trial is optional after owner video feedback.
- Full 23-test host suite passed, plus both exact-generation physical gates.

## Follow-up

Owner should confirm 480i picture is actually visible, label **V23**, living filaments/texture, smoothness, and controls: analog stick/D-pad move, A plant, B clear, Z ripple, L/R biome, C-Up/Down radius, C-Left pause, Start reset. The current 7.70 display iterations/s is only about 0.77 whole-world generations/s. If visual responsiveness suffers, investigate a higher-rate 256×240 world mapped to 480i versus more complete native-resolution recomputes. Preserve owner's subjective judgment separately from guest performance numbers.
