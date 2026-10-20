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

## v2.1 (session fit) - 2026-10-19 21:xx PDT

Source commit `456b244` (builder/main.c/verifier/runner/tests). Host build + host tests only; no console, cart, USB or SD touched.
Timed path unchanged: `MOEP` lines are `debugf` only, emitted at case start/end in `main()` and every 32 prefill steps (before `start=ticks()`); the new `--prompts` option is the prompt *count* (the old prompts-JSON option is now `--prompts-file`).

| build | args | ROM sha256 | manifest reps x prompts |
|---|---|---|---|
| `build_v21_r1p2` | `--reps 1 --prompts 2` | `66d88da9989e6ac22203eb2c7a2a2363903314cb86e40ea0f07c99df8e3453bf` | 1 x 2 |
| `build_v21_default` | `--reps 3 --prompts 5` | `9459d5cd7bb9977b7bd623eef340a160c475ba1db024dda164e5bda0915f1b42` | 3 x 5 |

Both under `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/`; ROM size 50,397,184 B each (unchanged from v2 `174fd871`).

Checks:
- Oracle: `build_v21_default` expected rows == `build_v2_rsp` rows (60/60); `build_v21_r1p2` rows == v2 rows with prompt<2 (24/24). All 100 asset hashes (weights, prompts, router, 96 banks) identical across v2, default and r1p2.
- Source hashes: restaging with the committed builder; manifest `builder` and `main.c` hashes equal the committed files in both builds. Versus v2 only `main.c`, `heldout_expected.h` (new `T64_MOE_REPS/PROMPTS` defines) and `builder` hashes differ.
- Tests: `T64_HELDOUT_C_MOE_BUILD=<dir> python3 -m unittest experiments.t64_quality.test_heldout_c_moe_v1 -v`: 11 tests OK, 0 skipped, for both builds.
- Limitation: no synthetic full-SRAM 1-rep/2-prompt verifier capture test exists (the v2 test file had none to extend); instead the tests cover the manifest count contract (missing/out-of-range rejected), the build-time expected header, the manifest/oracle consistency, and the no-`MOEP`-in-timed-window source check. The verifier's rejection of extra rows follows from its exact row-count and interleaved-order checks (reps x prompts x 4 x 3 rows, reps x 4 summaries), not a dedicated test. `build_v2_rsp` no longer validates (its manifest lacks the counts); use the v2.1 builds.

HIL command (one session, ~430 s expected; repeat with new output dirs for more sessions):
```
python3 scripts/run_heldout_c_moe_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v21_r1p2' --output '/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/hil_capture_v21_r1p2_s1'
```

## v2.2 (named failure steps) - 2026-10-19 PDT

Source commits `4481f0b` + `b210165` (indentation build fix). Host build + host tests only; no console, cart, USB or SD touched.

- Shared `hardware_telemetry.c`: `ERROR,`/`STATUS,` lines also go to USB `debugf` (fail-fast for the runner).
- `heldout_c_moe_v1/main.c`: `sd_geometry_check` now follows ROM A (`heldout_rom_a_x6_sd_v1/main.c:61-94`): `cart_init()` + `cart_type == CART_SC` check, `cart_card_init()`, LBA0 read into a static 16-aligned buffer, `t64_sd_geometry_from_sector0`; named `ERROR,sd_cart_init|sd_card_init|sd_geometry,lba0_read=1|sd_geometry,range_not_covered=1`. It runs once at boot before the case loop (SD case 3 is always built), so a failure arrives in seconds. Timed code and oracle untouched.

Build `build_v22_r1p2` (`--reps 1 --prompts 2`): `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v22_r1p2`, ROM sha256 `4ce57b0b5374770f77d8d6f9beb224b56e5f36fa69e23738e895d393074ff717`, 50,397,184 B, 96 banks, 24 oracle rows.
- Oracle: rows identical to `build_v21_r1p2` (24/24).
- Tests: `T64_HELDOUT_C_MOE_BUILD=<build_v22_r1p2> python3 -m unittest experiments.t64_quality.test_heldout_c_moe_v1`: 12 OK, 0 skipped (adds boot-SD source test).

HIL command (not run):
```
python3 scripts/run_heldout_c_moe_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v22_r1p2' --output '/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/hil_capture_v22_r1p2_s1'
```

## v2.3 (plan match: cached_wait overlay + I-cache layout) - 2026-10-19 PDT

Source commit `7038988`. Host build + host tests only; no console, cart, USB or SD touched.

- GEMV overlay: builder now stages `benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S` as `rsp_scaled_i4.S` (as ROM A / X5). Staged copy sha256 `81edb30a260fa62bae6fa8ed41828e0ff0afd20c389b6a180032a0905365cdb7` (equals the repo file; in `build_v23_r1p2/source/benchmarks/n64/e2e_decoder_v1/rsp_scaled_i4.S`, manifest `gemv_overlay_sha256`).
- Call sites: MoE `rsp_gemv`/`rsp_key`/`rsp_val` in main.c are identical in command ID (1), argument layout and `rspq_flush(); rspq_wait();` protocol to X5's `rsp_gemv` (`heldout_x5_pingpong_v2/main.c:102-110`); the core already uses the same `profile_core` as ROM A/X5. No host flag polling in either. No call-site change was needed.
- Link order: `main.o e2e_core.o moe_contract.o ...` (was `main.o moe_contract.o e2e_core.o`), matching ROM A/X5 for the shared objects.
- New `scripts/check_icache_alias.py` (+ `scripts/test_check_icache_alias.py`, 4 tests OK). Whole-symbol-range check, so it is conservative. Builder runs it after link, fails on overlap, writes `icache_alias.json` and records it in the manifest (`icache_alias`).
- Alias check `attention:lrintf` (any_overlap, attention addr): ROM A control ELF: False 0x80012ae0; X5 build 24: False 0x800130e0; MoE v2.2: True 0x80014460 8 lines overlap (addr, lrintf at 0x80000870).
- Build `build_v23_r1p2` (`--reps 1 --prompts 2`): ROM sha256 `cddcd40e25a645761cc63b16793075ceb19f79b2c1a43d7998f462a9bb1f0e84`. v2.3 `attention` 0x80012ae0 (same as ROM A), `lrintf` 0x80000870; overlap False.
- Oracle: `expected.json` and `host_reference.log` byte-identical to build_v22_r1p2 (24/24).
- Tests: `T64_HELDOUT_C_MOE_BUILD=<build_v23_r1p2> python3 -m unittest experiments.t64_quality.test_heldout_c_moe_v1 scripts.test_check_icache_alias`: 17 OK.

HIL command (not run):
```
python3 scripts/run_heldout_c_moe_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v23_r1p2' --output '/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/captures/v23_r1p2_s1'
```
