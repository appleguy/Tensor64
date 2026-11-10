# PI timing v2: physical results

**Evidence:** MEASURED-PHYS, one N64 + Expansion Pak + SC64A9NQ69, firmware v2.20.2, CP0 Count 46.875 MHz. ROMs installed under `sc64_session` with bounded lock queue; console parked after each session. Pre-run predictions: `docs/research_notes/pi_timing_v2_predictions.json` (34c363ce). The probes use raw DMA, interrupt masking during transfers, and restore (5,5,15,1) before debug output. No DOM1 cycle sweep was repeated.

**Captures:** `/Volumes/NVM/Tensor64-Private/working/pi_timing_v2/20261110T155141Z_S` (size/contention, ROM `ffb30a7e`, strict PASS); `/Volumes/NVM/Tensor64-Private/working/pi_timing_v2/20261110T155352Z_S` (warm-soak ROM `5fffc527`, overall FAIL from the subsequent write experiment, soak independently revalidated below); `/Volumes/NVM/Tensor64-Private/working/pi_timing_v2/20261110T163702Z_S` (enabled-write ROM `78c66af0`, strict PASS). Captures contain USB logs, ROM, metadata and verifier output. Sources and ROM/ELF hashes are retained in sibling `pinned*` directories. The warm capture also contains an unrelated stale `pi_dom1_soak_probe_S.elf` copied by the generic runner; use `pi_timing_v2_warm_S.elf` and the pinned hash instead. The first cancelled lock wait never uploaded a ROM.

## DMA size — MEASURED-PHYS

Each row uses 128 aligned, idle-bus transfers at each timing, each compared word-for-word with the generated cart payload. Table gives median CP0 ticks and decimal MB/s. The destination is invalidated before, and exact comparison happens outside, the timed interval; these are raw DMA timings, not runtime end-to-end costs. All counts, timing readbacks and comparisons passed.

| bytes | fast ticks | fast MB/s | control ticks | control MB/s |
|---:|---:|---:|---:|---:|
| 512 | 1,286 | 18.663 | 1,664 | 14.423 |
| 1,024 | 2,511 | 19.116 | 3,283 | 14.621 |
| 2,048 | 4,990 | 19.238 | 6,522 | 14.719 |
| 4,096 | 9,932 | 19.331 | 13,008 | 14.760 |
| 8,192 | 19,771 | 19.422 | 25,978 | 14.782 |
| 16,384 | 39,510 | 19.438 | 51,885 | 14.802 |
| 32,768 | 78,962 | 19.452 | 103,700 | 14.812 |
| 65,536 | 157,854 | 19.461 | 207,336 | 14.817 |
| 131,072 | 315,685 | 19.462 | 414,579 | 14.820 |
| 262,144 | 631,204 | 19.468 | 829,142 | 14.820 |
| 1,048,576 | 2,524,786 | 19.468 | 3,316,401 | 14.821 |

**Fit (ANALYTIC from MEASURED-PHYS):** unweighted ordinary least squares across the eleven median points, `ticks = a + b * bytes`, gives fast `a=57.967 ticks = 1.237 µs`, `b=2.407765 ticks/B = 19.468 MB/s`, maximum absolute residual 36.53 ticks; control `a=54.429 ticks = 1.161 µs`, `b=3.162714 ticks/B = 14.821 MB/s`, maximum residual 18.65 ticks. These are effective fitted intercepts, including issue/poll instrumentation, **not** full ISR, scheduling, cache, synchronization or opportunity costs; one session is not a confidence interval. The old ~0.22 ms 64 KiB residual relative to ideal strobes is mostly byte-dependent, not a per-DMA setup cost. The frozen directional prediction and 64 KiB rates held; the prediction deliberately did not assume that old residual was a fixed intercept.

## Runtime chunking — source geometry + ANALYTIC projection

The pinned G3 synthetic runtime's `x5v6_main.c` `chain_hw_start` and `chain_hw_second` issue one shared and one selected-expert DMA per layer; `x5v6_chain.h` chains them into one ring load. The five core-image headers for `t75_pass27_sample_v3/g5l2` each contain two layers with shared **883,328 B** and expert **495,360 B**. Thus a steady token has ten of each, 20 weight DMAs and 13,786,880 weight bytes (additional input/SD traffic excluded). Dynamic routing means the selected expert is not generally adjacent to the shared bytes; ring ownership and computation dependencies also constrain merging.

Using the fast fit, the **raw fixed intercept is 0.0247 ms/token** for those 20 transfers. An idealized, zero-extra-byte 10-DMA arrangement saves **0.0124 ms/token**; an unconstrained one-DMA lower bound saves **0.0235 ms/token**. Neither is a demonstrated legal schedule: the combined per-layer 1,378,688 B exceeds the measured 1 MiB range, the expert is route-dependent, and changing storage or prefetch can add bytes and delay compute. Do not spend RDRAM or read unselected experts merely to save this intercept; retain current chunks absent an end-to-end demonstrated benefit. These estimates exclude interrupt, cache maintenance and any overlap effects and are not token-latency predictions. The frozen prediction intentionally left token saving unspecified.

## Contention — MEASURED-PHYS stress, runtime-duty case blocked

At fast timing, 64 KiB, 128 transfers each, exact compare:

| load | median ticks | MB/s | time slowdown vs trailing idle |
|---|---:|---:|---:|
| idle | 157,845 | 19.462 | 0% |
| CPU uncached sequential read-modify-write | 160,187 | 19.178 | 1.48% |
| SP DMA back-to-back 4 KiB RDRAM↔DMEM | 163,667 | 18.770 | 3.69% |

The test uses CPU-driven repeated SP DMA, not an RSP executing the runtime microcode. **Blocker for the requested runtime-duty measurement:** current G3 telemetry does not measure SP DMA busy intervals or RSP execution time, so the runtime's duty cycle cannot be derived from its PI-chain/CPU-queue bins (`benchmarks/n64/g3_champ16k_runtime_v1/SPEED_PROFILE.md`). The back-to-back engine test is a stress case, not a runtime-duty result or a proven bound; the CPU load is uncached RMW rather than the runtime's measured miss trace. Both slowdowns match the frozen directional prediction. Instrument SP/RSP timestamps before claiming runtime-specific contention.

## Fast writes — MEASURED-PHYS

The first warm-session write trial returned 8,388,608 mismatched words per candidate; that whole session is preserved as **FAIL**, not treated as timing evidence. That ROM did not enable SC64 ROM writes or include a write control. The subsequent probe explicitly enabled `ROM_WRITE_ENABLE` via SC64 configuration under control timing, saved/restored the prior setting, and bracketed both candidates with control writes. Each row wrote 32 MiB total in 64 KiB blocks over a disposable 8 MiB cart-SDRAM window outside the 24 MiB ROM and USB staging, then read each block back under control timing and compared all 32-bit words (therefore all bytes).

| write timing | bytes | bad words | timeouts |
|---|---:|---:|---:|
| (5,5,15,1) control before | 33,554,432 | 0 | 0 |
| (5,4,15,0) | 33,554,432 | 0 | 0 |
| (5,4,15,1) | 33,554,432 | 0 | 0 |
| (5,5,15,1) control after | 33,554,432 | 0 | 0 |

Prediction of possible exactness is supported for these DMA-to-SDRAM writes on this console, not established for USB/SD register or protocol traffic, other addresses, temperatures, or firmware. This does **not** alone justify stopping timing switches for USB and SD.

## Warm soak — MEASURED-PHYS

The guest remained powered and spinning for **84,375,007,201** CP0 ticks before the test (>1,800 s); then 32 candidate blocks of 32 MiB were read and exactly compared, bracketed by clean controls. Result: **1,073,741,824 bytes, zero mismatched words, zero timeouts** at (5,4,15,0). `scripts/verify_pi_timing_v2_soak.py` independently validates the complete warm/soak/control records despite the later failed, write-disabled experiment; its derived output is saved separately as `verify_soak_derived.json`. The frozen zero-mismatch prediction held. Rule of three, assuming independent opportunities: 95% upper bound **2.794e-9 per byte** or **1.118e-8 per 32-bit word**. The same payload is revisited and errors may be correlated, so this is not a guarantee for other data or devices. No cold-start run or temperature measurement was available.
