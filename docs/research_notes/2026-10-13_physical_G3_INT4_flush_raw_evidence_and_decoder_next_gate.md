# Tensor64: strict raw-ROM and SRAM re-verification of physical G3 INT4 / PI

**Date:** October 13, 2026. This is a repeat **offline audit of previously captured real N64 execution**, NOT a new upload, reboot or run on the Nintendo 64. It complements the synthetic MoE routing and current-kernel PI/RSP overlap feasibility work in `2026-10-13_moe32_QAT_INT4_physical_next_gates.md`.

## Source identities and results

Independent `experiments/t64_quality/reaudit_archived_G3_INT4_flush_physical_v1.py` invoked the existing strict `scripts.verify_grouped_stream_physical.verify` directly against **each original 18 MB ROM**, its original raw **32 KiB SRAM save** and exact build manifest. Each verified ROM SHA256, SRAM SHA256, payload CRC and DONE state, guest ROM build ID, distinct synthetic 4,227,072-byte G3 groups, 3 recurrent reuse passes, expected 256-token KV/prefetch allocations, production INT4 output signature and 3 physical paired PI/INT4 timing samples. No data read from the live console and no power cycling, interrupting jobs or tape operations.

| Physical N64 ROM (prefix) | PI speed, decimal MB/s | Median concurrent / serial | Fraction of isolated RSP work hidden by concurrency |
| --- | ---: | ---: | ---: |
| `4a0c7b00dcd1`, **no explicit rspq_flush()** | **11.980916** | **0.999973** | effectively 0% |
| `535af8ebfaba`, **explicit rspq_flush()** | **11.980765** | **0.893885** | ~99.4% |
| `27b0ca79b878`, explicit flush plus heap audit | **11.980892** | **0.894797** | near complete overlapping of small INT4 fixture |

The INT4 fixture was **actual deployed production RSP GEMV code** (32×64 INT4 block, repeated 2048 times, 4,194,304 MACs), and its output matched the independent reference. The concurrently transferred PI payload was one **4.23 MB synthetic G3 weight group**, not learned model weights. Verified physical DMA profile 5/7/15/1. Relative to the serial reference, explicit `rspq_flush()` saved **~10.6% measured elapsed time** for this workload, whereas simply queueing the RSP work without flushing was effectively serialized.

**Heap instrumented capture**: observed peak **7,780,752 bytes** used with **326,088 bytes** minimum remaining (of 8,106,840 bytes reported heap), while the 256-token hot KV reservation and group/prefetch slabs were simultaneously allocated. This does **not** prove full decoder resident fit: there was no complete attention, tokenizer sampling, actual model inference, complete activation/stack and all live state high-water. A few hundred KiB of observed headroom is not ample enough to declare safety.

The original ROMs and raw SRAM are private under:
`/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/grouped_pi_g3_{4a0c7b00dcd1,535af8ebfaba,27b0ca79b878}/`.

Machine-readable committed re-audit:
`docs/research_notes/2026-10-13_physical_G3_INT4_ROM_SRAM_flush_reaudit_v1.json`.
The strict analysis was independently run against actual original files, not only copied summary JSON.

## How this changes the live N64 research frontier

1. **PI link rate**: 11.9808–11.9809 MB/s physically verified under 5/7/15/1. **14 MB/s has not been demonstrated**. At 11.98 MB/s, G11's 12.42MB/token streaming budget alone makes 1–1.5 tok/s unattainable, while idealized MoE32 E256 (~6.21MB/token) and E128 (~5.42MB/token) leave room for compute if expertly scheduled.
2. **RSP overlap is real but requires explicit dispatch**: the production INT4 routine can run alongside a full-group PI transfer on N64. Physical evidence has now demonstrated that omitting `rspq_flush()` can destroy the overlap, despite the workloads being independently executable. Promote queue-flush instrumentation as a P0 N64 scheduling invariant.
3. **Do not promote to full decoder tok/s**: streaming group plus repeated tiny GEMV is **not** a full 12- or 18-effective-step autoregressive decoder and did not use its trained weights. Next physical lane must pin and run a complete staged quantized decoder with real attention, hot KV, output head, expert fetches and activation precision; verify actual generated tokens and complete heap high-water.
4. **Do not steal hardware from other research lanes**: another agent was observed investigating N64 linker/runtime files during this increment, although SC64 serial `lsof` showed no holder. Therefore no new ROM was deployed or console reset in this lane. A future live capture should use the central exclusive SC64 lock and user-authorized power policy with source/ROM SHA and SRAM CRC gates.

## Conditional matched next physical experiment

Prefer a **2 groups ×2 physical layers, 12 effective steps** with MoE32 E128/Top2 vs MoE32 E256/Top2, route_mode=`per_layer`, 256 resident KV, actual RSP INT4 GELU/SwiGLU and output projection, create-only 128/256KiB tiled PI double-buffer schedule, and timing windows free from AUX polling. Compare PI-only, RSP-only and jointly flushed/queued under identical ROM/weights, while measuring practical SRAM/heap high-water and **real generated-token throughput**. Use CPU/RSP/PI performance counter evidence, not additive analytical speed claims. The conservative/refined English/facts training remains blocked by the owner-preserving 16 GiB free-GPU admission threshold until inference permits.

No new Tensor64 model training or console operation happened in this re-audit.
