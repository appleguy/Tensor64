Incomplete: Exact integer RSP subkernels pass headless Ares and 128/128 trained T75, but full FP32 expert-FFN/norm+quant offloads, new guest ROM A/B and guest CPU command/DMA measurement remain unbuilt; ABBA is CLOSED.
Changed: lever10-only RSP ExpertUnpack and QuantSums, default-off host flags, native Ares bridge, four oracle tests, trained 128-token replays and diagnostic Tick repricing; no production source, SC64 or console touched.
Verify: `cd /Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/lever10 && ./build_rsp_offloads.sh && python3 -m unittest -v test_offloads && python3 run_ares_offloads.py --mode off && python3 run_ares_offloads.py --mode expert && python3 run_ares_offloads.py --mode quant && python3 run_ares_offloads.py --mode both`; Tick: from repo root, `/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3 -m codesign.binding_chain_750.lever10.tick_reprice`.
Measured: 128/128 each arm; expert 5,134 Ares RSP cycles/call (3.285760 ms/token, 204,800 DMA B/token); quant 4,748 cycles/call (3.114688 ms/token, 43,296 DMA B/token). Diagnostic Tick CPU/RSP/PI utilization 20.193/44.083/88.386%; optimistic expert +0.465 ms/token, corrected -2.207; quant -0.045 ms/token (not PHYS).
Next: Build a truly opt-in guest ROM and measure CPU RSPQ submission, SP-DMA service and overlay switching in full headless Ares before reconsidering either kernel for ABBA.

## Scope and evidence

- Source and generated outputs are **only** under `codesign/binding_chain_750/lever10/`. No external file modified. Existing trained assets and ROMs are read-only inputs.
- New `rsp_offloads.S` is a real RSPQ overlay, linked by `mips64-elf-gcc` using libdragon's `rsp.ld`. Its `.text` is 1,072 B of 4,096 B IMEM, `.data` 3,104 B of 4,096 B DMEM. The sidecar is **not registered by the guest ROM**.
- `ExpertUnpack_Run` reconstructs exact signed 640 × Q6 int32 from paired 16-bit halves in two chunks, with 4 SP DMA transfers and 5,120 transferred bytes per call. It replaces only the integer unpack operation, NOT FP32 scale epilogue or SwiGLU `expf`.
- `QuantSums_Run` computes eight exact 64-way signed int16 sums, with 2 SP DMA transfers and 1,056 bytes per call. FP32 `sqrtf`, normalization, dynamic scale and `lrintf` remain on CPU.
- `ares_offload_bridge.cpp` executes the ACTUAL linked RSP instructions in Ares interpreter and services SP DMA via an in-process memory bridge. The bridge **does not model physical SP DMA latency** and **does not run the guest VR4300 CPU/RSPQ queue**.
- `run_ares_offloads.py` stages shadow host replay and injects Ares results into the exact decoder. `--g3-rsp-expert-ffn` and `--g3-rsp-norm-quant` are **default OFF in this host harness only**, not new production ROM flags. Off-mode `e2e_core.c` is byte-identical to its pre-existing source (`SHA256` below). Original pinned lever3 off ROM also agrees with its original byte copy; lever10 **did not generate/compare new off/on ROM images**.
- `ARES_OFF.json`, `ARES_EXPERT.json`, `ARES_QUANT.json`, `ARES_BOTH.json` each prove 128/128 exact T75 output lines, including their original CRC fields. The expert-only arm executes 5,120 RSP calls, quant-only 5,248, and both arm exercises both counts with zero mismatches. Edge and randomized integer fixtures: 4/4 tests pass.

## Kernel occupancy and cost ledger

All RSP times below are emulator-clock work converted using the documented 62.5 MHz RSP clock. They are **not** elapsed guest ROM time or physical SP DMA service. Numbers are sourced from `ARES_BOTH.json` and `TICK_REPRICE.json`.

| Kernel | Calls/tok | Ares RSP cycles/call | RSP ms/call | RSP occupied ms/tok | SP DMA calls/tok | SP DMA bytes/tok |
|---|---:|---:|---:|---:|---:|---:|
| expert Q6 unpack | 40 | 5134 | 0.082144 | 3.285760 | 160 | 204,800 |
| quant group sums | 41 | 4748 | 0.075968 | 3.114688 | 82 | 43,296 |
| **combined** | **81** | n/a | n/a | **6.400448** | **242** | **248,096** |

The Ares CPU integration cost is **unknown**, because only the RSP core is invoked in this bridge. The earlier lever8-v2 *physical software-observed, non-exclusive* candidates were: submit 0.003961430 ms/call, syncpoint issue 0.003120325 ms/call, cache operation 0.003648993 ms/call. Assuming two cache operations yields 0.014379741 ms/call, or 1.164759 ms/token for 81 calls; these are not Ares measurements or guaranteed exclusive CPU service.

No exclusive physical service timing for the new 1,280-byte or 32-byte SP DMAs exists. The Tick model uses an expressly **illustrative** 65.4 MB/s throughput proxy (not a measured rate for these kernels), creating 0.078287 / 0.016147 ms/call speculative SP demand. DMA does not magically become free when Ares services it instantaneously. Overlay swap, cache coherence and actual guest queue cost are unknown.

## Conditional Tick repricing and ABBA gate

- Expanded G3 diagnostic Tick baseline: **801.257621 ms/token** versus historical physical control **783.774520 ms/token**. The model has **61,984 service events assigned diagnostic zero**. This is **not** a fully certified full-token prediction.
- Baseline conditional resource occupancy: CPU **20.193%**, RSP **44.083%**, PI **88.386%**, SP DMA **0.000%** (SP DMA zero reflects missing prices, not idle physical bus). The inserted RSP kernels add **6.400448 ms/token** of RSP resource demand before overlap.
- Expert: with no exclusive CPU credit, Tick saves **-1.048832 ms/token** (regression). At the maximal observed *inclusive* q6-conversion CPU span, **+0.464640 ms/token** under optimistic removal of the full span, which incorrectly treats the still-required float conversion as eliminated. The realistic true credit is smaller and unmeasured.
- Quant: removed CPU group sums have no exclusive CPU price. At zero CPU credit, saving **-0.745323 ms/token**; at a hypothetical 0.100 ms CPU credit per call, saving **-0.045397 ms/token**. It regresses throughout the tested sweep.
- Lever3 historical observed-minus-predicted error is **2.671320 ms/token**, which is a **model-error stress only**, not a transferable surcharge. After that stress, the optimistic expert/quant savings are **-2.206680 / -2.716717 ms/token**. Neither is robustly positive.
- Therefore **no ABBA RUNBOOK** was created. Both opt-in host arms are experimental. The physical console/SC64, WRX80, model servers and any production build were untouched.

## Pins, verification and limitations

- Original host `e2e_core.c` and lever10 default-off shadow copy both SHA-256 `356680d05ca11b71482f0486b5a5d9fedfb84f8b1da5c02e9e911ee975111377`.
- Preexisting lever3 reference ROM and its original copy SHA-256 `9e17ef60fc56fe6ed68ca59971ca4611522d61c835d5faf1828f3fb6a09081d5`. This is an existing ROM A/A pin, **not proof of a newly built lever10 ROM**.
- Ares adapter library SHA-256 `1ce10b1288d83d1ac4a6d2da27b64fc9be29f616a3059966284d61abe4b3eaba`, upstream Ares commit recorded in `ares-offloads-build-receipt.json`.
- `./build_rsp_offloads.sh` rebuilds the sidecar and pinned Ares adapter without modifying external sources. The four mode replay commands on the `Verify:` line are exact reproductions, using the pinned trained T75 assets and software bridge. `TICK_REPRICE.json` is the source for conditional resource utilization and scenario deltas.
- **Missing requirements:** the full FP32 computational offloads, generated default-off/opt-in N64 ROM parity, fully headless Ares guest T75 execution of those new ROMs, exclusive guest CPU command and SP DMA costs. Those must pass before ABBA can be considered.

**Single next step:** Build a truly opt-in guest ROM and measure CPU RSPQ submission, SP-DMA service and overlay switching in full headless Ares before reconsidering either kernel for ABBA.
