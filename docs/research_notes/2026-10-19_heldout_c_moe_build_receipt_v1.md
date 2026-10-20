# Held-out C X3/X4 MoE ROM build receipt (2026-10-19)

## Outcome and evidence scope

Built one four-case ROM for the held-out C family and added a strict offline SRAM verifier plus a locked SC64 capture runner. This task was limited to ROM build and host tests; no console, cartridge, USB, serial or SD operation was performed. The ROM and host oracle are build artifacts, not physical performance evidence. Physical timing, measured RDRAM high-water, SD geometry and output parity remain for the authorized HIL run.

- ROM: `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_final4/heldout_c_moe_v1.z64`
- ROM SHA-256: `df7150555780214f0055e5bb8ae4f31f66e49914889a74cfc88f5471f05e1ac3`
- ROM size: 50,397,184 B (`0x3010000`), below the `0x3FE0000` cart SDRAM ceiling.
- Pinned core source: `8e7337057853f83fef50a248f608a7dc95309652`.
- Exact HIL command: `python3 scripts/run_heldout_c_moe_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_final4' --output '/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/hil_capture'`

The build manifest records every DFS asset range and SHA, source fingerprint, ROM/ELF/oracle hashes, and the exact cart layout. The complete strict verification command used by the runner is `python3 experiments/t64_quality/verify_heldout_c_moe_v1.py --build <build-dir> --sram <capture>/telemetry.sav`.

## Cases and execution contract

The shared source is the SOL5 resident decoder path with deterministic random INT4 weights, a full tied vocabulary head, three physical layers and four recurrent loops. Case order is interleaved for every prompt and repetition.

| Case | Decode behavior |
|---|---|
| `ctrl_resident` | Resident shared FFN 1024; no router or expert PI traffic. |
| `x3_moe8` | Shared FFN 512 plus one top-1 INT4 expert per layer from 8 choices. |
| `x4_moe32` | Shared FFN 512 plus one top-1 INT4 expert per layer from 32 choices. |
| `x3_moe8_sd8` | Same MoE8 decode plus eight random, read-only SD sector reads at token start, serialized with outstanding PI. |

MoE routing uses three CPU scalar C GEMVs over random signed INT8 router weights and the previous token's final-loop hidden state for each physical layer. Each selected expert stays in its layer's RDRAM slot for all four loops. After its final use, the next token's expert fetch starts in that slot. Always-fetch mode issues three 417,792 B expert transfers per decoded token, including repeats; router picks and per-token reuse-policy savings are retained in compact oracle records. The expert FFN runs on CPU from the streamed bank; shared and expert gate/up/down GEMVs remain separate. Expert work is decode-only; prompt processing uses the shared path, then the final prompt hidden state routes and prefetches the first decode experts.

Prompt/context protocol is context 128, 126 prompt tokens and 3 generated tokens across five fixed prompt fixtures. The baseline builder uses a different prompt/generation split; the shorter prompt and three outputs preserve a 128-token context while exposing two decoded-token route transitions for reuse analysis. This is a deliberate plan deviation.

Expert banks contain three 512×512 INT4 matrices. Their scale layout uses 8,192 B per matrix, so each matrix occupies 139,264 B and each layer/expert bank occupies 417,792 B. X4 stores all 96 banks (40,108,032 B) in the ROM DFS; only three selected banks (1,253,376 B total) are resident in RDRAM at a time. The full bank set is never copied to RDRAM.

## Cart SDRAM map

Ranges below use cartridge ROM-relative byte addresses and half-open intervals. The ROM base is `0x10000000`; the reserved cart SDRAM limit is `0x3FE0000` (66,977,792 B). All code and DFS payloads sit inside the ROM image. The save/telemetry SRAM is a separate cartridge resource, outside this ROM SDRAM map.

| Range | Contents |
|---|---|
| `[0, 6,352)` | ROM header and IPL3. |
| `[6,352, 7,376)` | N64 TOC. |
| `[7,424, 215,416)` | ROM code and data. |
| `[215,416, 282,441)` | ROM symbols. |
| `[282,448, 50,390,608)` | DragonFS image: directory, tables and assets. |
| `[50,397,184, 66,977,792)` | Unused cart SDRAM after the padded ROM image. |

DFS resident model assets are `weights1024.bin` `[40,466,768, 46,021,456)`, `weights512.bin` `[46,021,712, 50,387,536)`, `router.bin` `[40,417,360, 40,466,512)` and `prompts.bin` `[40,415,568, 40,416,864)`. Each expert file has its own exact range in `manifest.json`. Per-layer ranges follow `start = base + expert_index × 418,048`, `end = start + 417,792`, for expert indices 0–31; bases are 282,960 (layer 0), 13,660,496 (layer 1) and 27,038,032 (layer 2). The 256 B between successive banks is DragonFS directory metadata. X3 consumes experts 0–7; X4 consumes all 32 per layer.

## Host verification

Builder host oracle produced 60 rows (four cases × five prompts × three outputs). The build compiled successfully with the pinned libdragon toolchain. The strict verifier validates build/ELF/oracle/source hashes, ROM identity/header, candidate geometry, all 100 DFS asset ranges, the cart limit and (on an HIL capture) the DONE/CRC SRAM envelope, interleaved three-repetition output vectors/logits, stage totals, PI/SD accounting and the 7,597,480 B RDRAM safety limit.

Command run: `T64_HELDOUT_C_MOE_BUILD=/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_final4 python3 -m unittest experiments.t64_quality.test_heldout_c_moe_v1 -v`

Result: **7 tests passed**. Coverage includes deterministic bank/router generation, candidate geometry acceptance, build manifest/range validation, and strict rejection of truncated/non-capture SRAM. The ROM builder itself reported `oracle_rows: 60`.

`capacity_candidates_v1.py` accepted and normalized all four candidate entries and evaluated their geometry. Its full report command then stopped at the built-in trainer expressibility smoke because this Mac Python lacks `torch` (`ModuleNotFoundError: No module named 'torch'`). The direct geometry acceptance test passes; the capacity tool was not modified.

## Deviations and limitations

- The simulator JSON format accepts model geometry and the declared schedule/traffic extensions, but does not execute a timed 126/3 prompt/decode protocol or express the per-token router-pick trace and aggregated stage metrics. Those are carried by ROM telemetry and the strict verifier.
- Shared and expert pass detail is accumulated per case/repetition across 15 decoded tokens; the report exposes the total and per-FFN-pass mean. Router picks and reuse savings are retained for each decoded token.
- The weights, router and prompts are deterministic synthetic random fixtures, not a trained checkpoint or quality evaluation. The SD checksum is diagnostic only and its data does not enter the decoded vector/logit path.
- The verifier can establish only the captured run's recorded timings and memory accounting. Physical acceptance requires the HIL command above; build and host tests do not establish N64 timing or measured high-water.

## v2 (expert gate/up on RSP) - 2026-10-19 21:0x PDT (supersedes v1 above; v1 was never run)
- Source ffa392c (Sonnet medium): expert gate/up `expert_cpu_gemv` -> `be->gemv`, same as the expert down and all shared GEMVs.
  RSP preconditions hold: 512x512 (rows%32, cols%64), slots `memalign(64, BANK_BYTES)`, matrices at 139,264 B (64-aligned) offsets,
  `moe_wait` invalidates the slot after `dma_wait` (and `moe_issue` writeback-invalidates before the async DMA).
- Build `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v2_rsp` (t64-codesign, guard OK), ROM sha256
  `174fd87186cd7565d0db0955080b6492ef6d410162f67f51f657a1549300cde6`, 50,397,184 B, 96 expert banks, 60 oracle rows.
- Oracle: `expected.json` results identical to build_final4 (RSP GEMV is bit-exact to the CPU integer reference).
- Host tests: `T64_HELDOUT_C_MOE_BUILD=<build_v2_rsp> python3 -m unittest experiments.t64_quality.test_heldout_c_moe_v1` -> 7 OK.
- HIL: `python3 scripts/run_heldout_c_moe_v1_physical.py --build /Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v2_rsp
  --output /Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/captures/<name>`. Frozen predictions:
  `2026-10-19_heldout_c_moe_predictions_v1.md`.
