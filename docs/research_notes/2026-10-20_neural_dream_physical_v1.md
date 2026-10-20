# Neural Dream Sculpture: physical N64 and image-trained NCA checkpoint

**Date:** 2026-10-20, PDT. **Lane H (graphics experiment)**. **Status:** 4 stable continuous physical captures, 3 bounded diagnostic captures (1 crash, 2 no-crash), one further background-rate run blocked cleanly by W7 ownership. All original raw USB logs, ROM hashes, frame screenshots and metadata remain private under `/Volumes/NVM/Tensor64-Private/working/neural-dream-*`. The `run_physical.py` harness holds `sc64_session` with a 1-second lock deadline and AUX teardown. No other jobs were interrupted.

## Apparatus and evidence classes

- **MEASURED-PHYS:** original NTSC N64 with 8 MiB RDRAM Expansion Pak, SummerCart64 SCv2, USB serial `SC64A9NQ69`, Mac Pro host. Measurements are from CP0 Count on device and host timestamps of the USB text log. Video output was *not* captured over HDMI.
- **PHYSICAL RDP BUFFER:** a separate diagnostic ROM waits for RDP completion, samples every fourth pixel of the 320×240 RGBA16 framebuffer to an 80×60 RGB5551 grid, records each row plus a XOR signature over USB, and yields a derived PNG. This proves color-buffer data exists; it is not evidence about VI filtering, DAC, monitor display or full-resolution visual quality.
- **HOST-ONLY:** NumPy image NCA training/evaluation and integer-reference parity. These do not establish N64 speed or quality after unlimited recurrence.
- **UNMEASURED:** isolated RSP/RDP service time and utilization, CPU/RDP overlap, delivered VI field rate, screen capture/video of moving art, and Tiny3D-versus-RDPQ comparison. The existing log's `submit_us` is a CP0 interval enclosing neural updates, CPU mesh generation, RSPQ command submission, and possible backbuffer wait. Do not mislabel it as isolated RDP time.

## Physical baseline, source commit e932d2e

| Mode | Private capture path suffix | ROM SHA-256 | Report blocks | Neural/preparation interval/frame | Submit interval/frame | Observed USB-frame rate |
|---|---|---|---:|---:|---:|---:|
| CI8, 12-hidden Gray-Scott surrogate, flat background | `neural-dream-ci8-20261020T173855Z` | `14609dfa0f2d936043e49977a8dc424a57bb58529b0d3b943149890368495750` | 5 | 8,289.8 µs | 28,364 µs | 35.36 FPS |
| CI4, same architecture | `neural-dream-ci4-20261020T173945Z` | `3666985431a595019d4b5c957437ce566fb24294aee48c0f7218e412f2b1d721` | 6 | 8,383.7 µs | 28,202.2 µs | 35.53 FPS |

No logged crashes in either. CI4 versus CI8 effect is smaller than uncontrolled session variation and should **not** be claimed as a meaningful throughput improvement.

## New image-target neural model

Implementation: `experiments/neural_dream_sculpture/train_image_nca.py`, 4 local inputs (two cell states, two 4-neighbor Laplacians), 24 ReLU hidden, 2 outputs, 20-step unrolled NumPy BPTT, 12 training images, 5 held-out image seeds. Targets are self-generated marbled-contour reference **images**, not local PDE derivative labels. No external/restricted images, neural inference service, GPUs or paid resources.

Model: 144 learned Q8 weights, 26 learned float biases, `image_nca_weights.h`. On held-out image frames, zero-start MSE `0.0899048`; float recurrent MSE `0.0312633`; Q8 recurrent MSE `0.0317660`; average spatial contrast std `0.237637`. The new model and image generation are **independent implementations**, not the exact μNCA architecture or VGG-style perceptual loss from the cited papers. Current target images are mathematically synthesized, not curated artistic photographs or textures.

Fixed-point N64 inference uses 8-bit Q8 weights, int32 accumulators, Q8 integer input features, activation clamp and FP32 integration. Host parity across held-out 20-step rollouts: mean-square numerical difference `6.05e-7` (max absolute `0.00553`); fixed image MSE `0.0317597` versus float `0.0317660`. This is not bitwise-equivalent; differences were accepted based on held-out image error.

## Physical new-model comparison

| Mode | Capture suffix | ROM SHA256 | Reports | Neural/preparation interval/frame | Submit interval/frame | USB-frame rate |
|---|---|---|---:|---:|---:|---:|
| 24-hidden image NCA, Q8 stored + FP32 inner math | `neural-dream-float-20261020T175149Z` | `00b4f155b69153b60c062eda7e0dfdadc410c4787a6f7115571e2bbea87727ae` | 3 | 14,571 µs | 36,854 µs | 27.34 FPS |
| Same weights, integer-accumulator inner math | `neural-dream-fixed-20261020T175248Z` | `b69b2ecbf043d6235deb449918db170a3fcd57d34ecd614df675a3bc30b9ef7e` | 4 | 8,959.2 µs | 29,610 µs | 34.01 FPS |

Both completed with no logged crashes. Relative to FP32 inner math, integer accumulation reduces the CP0 neural/preparation interval by **38.5%** and improves host-observed FPS by **24.4%**. This is a physical-console matched-mode comparison, but single sessions have unquantified drift/variance; repeat alternating A/B before accepting a long-term throughput policy.

## Full-frame visual diagnostics and failure preservation

1. **Initial image-mode framebuffer probe:** `neural-dream-art-20261020T174639Z`, ROM `888c9f81fa1c9fcdd1218f1836406e4a603ea4889ab70d0704bf53bb8fe4eddb`: complete 80×60 framebuffer rows, XOR `0000d638`, 171 distinct RGB5551 values. Then **RSP crash** (rsp_queue / rspq_next_buffer at src/rspq/rspq.c:951), report `RSPQ: RDP Command queue: MISALIGNED`. Raw crash trace retained in that capture. This was a synchronized readback + continued rendering mode; the **ordinary non-readback version never crashed** in matched runs. Do not erase or relabel this failure.
2. **Fixed mode, enlarged and brighter 3D:** `neural-dream-fixedcap-20261020T175445Z`, ROM `c60ec2632922ba9aa99c2ddbd43d9675fc6df22c4e480852d3851a5e5ca5d56d`: 3 identical 80×60 images across three guest self-reboots, XOR `00004d6e`; 355 distinct colors; no logged RSP crash. The guest's `sc64aux_reboot` re-entered the cart ROM, so the diagnostic was revised to stop issuing further RSPQ commands and wait for host AUX teardown.
3. **Texture-driven kaleidoscope + enlarged sculpture:** `neural-dream-bgcap-20261020T175733Z`, ROM `438da0be4caef111ae54863d771fa796d1fb4c5cd6e5ce3027a20fb8c102532f`: exactly one 80×60 framebuffer image, XOR `00009a58`, 576 distinct colors, 0 black sample pixels, `PIX_CAPTURE_DONE`, no logged crash; successfully idled with interrupts on until host AUX reboot. Derived image `physical_kaleidoscope.png` is inside that **private** capture. The ordinary continuous version was compiled as SHA `05f4b196ee6a2201d37579327d897d97f958831185fb5e6b948207e47a340329` but was **NOT** physically benchmarked: the SC64 lock was acquired by W7 overlap ROM A operator PID 64953. Our 1s lock deadline failed without uploading or touching hardware.

The physically rendered artwork visibly has a colored torus and radiating patterned background. The current 32×32 neural tile and 80×60 diagnostic sample still make it blocky, so the next artistic work should explore NCA state upscaling, bilinear surface sampling, depth layers, temporal blending and color curation, not claim finished visual quality.

## Upstream research anchors

- Mordvintsev & Niklasson, **μNCA: Texture Generation with Ultra-Compact Neural Cellular Automata**, arXiv:2111.13545 (2021). 68-parameter minimum in published family; ours is independently designed and differs.
- Niklasson et al., **Self-Organising Textures**, Distill (2021): https://distill.pub/selforg/2021/textures/ . Demonstrates single-target-image texture training and perceptual feature loss; our v1 uses directly supervised synthetic target images.
- libdragon installed `rdpq_tex.h`: `rdpq_tex_upload_tlut` and `rdpq_tex_upload`, `rdpq_attach.h`: `rdpq_detach_wait`/show. Live pinned SDK is the direct source of C API behavior.
- Tiny3D remains out of tree: no pinned comparative Tiny3D build/performance evidence was produced; don't integrate on speculation.

## Safe next physical / aesthetic work

1. **Yield the HIL lock** until W7 releases it. Do not queue by polling or reset the console.
2. Once released, run the **continuous** kaleidoscope ROM under a fresh session to measure whether texture fill keeps 30+ FPS. If insufficient, compare geometry-only and palette-only controls and measure RSPQ/RDP fences separately. Avoid claiming service-level counters from an end-to-end CP0 interval.
3. Obtain actual external HDMI/VI captures if an authorized video capture path exists; framebuffer samples alone are insufficient.
4. A/B visually evaluated NCA generations: matched physics-fixed INT8 base, image-trained marble, target-trained caustics/botanical motifs, CI4 16-palette variant, dual texture layers; use perceptual metrics and blinded human preference without downloading copyrighted assets.
5. Improve neural compute scheduling (incremental tile update and possible RSP inference only if physical resource budget justifies it). Build a Tiny3D control only after evidence that 576 CPU-projected triangles are a meaningful remaining bottleneck.
