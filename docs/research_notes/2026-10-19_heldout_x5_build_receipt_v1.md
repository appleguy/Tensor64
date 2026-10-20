# Held-out X5 ping-pong ROM build receipt

> **Superseded for held-out validation:** v1 linked the plain E2E core and `resident_block_rsp_v2` GEMV path, so its “SOL5 resident path” label was incorrect. Keep the v1 section below as historical build evidence; use the v2 (SOL5 base) section for the held-out ROM and HIL run.

Date: 2026-10-19

State: **ROM and host checks complete; physical HIL not run**. This task is build-and-host-test only. No console, cartridge, USB, serial, or SD operation was performed.

## Cases and execution contract

The plan is `codesign/tools/heldout_x5_pingpong_plan_v1.json`, accepted by `codesign/tools/capacity_candidates_v1.py` as three candidates. The candidate descriptions follow `T64CSConfig.group_loop_counts` and the group-major loop in `T64CSHybrid.forward` (`experiments/t64_quality/t64cs_hybrid.py`): group A's three physical layers execute for two loops, then group B's distinct three layers execute for two loops. Both X5 groups are streamed; each group's weights are transferred once per forward pass and reused for its second loop. The existing simulator's `_stream_core_group_params` / `core_resident` schedule prices one active group buffer and no prefetch bank.

All cases use `d_model=512`, 8 query heads, 2 KV heads, FFN width 1024, a tied resident 8192×512 embedding/output head, context 128, 128 prompt tokens, and one generated token. The first base prompt is repeated to 128 tokens. The deterministic seed is 20261019; group B uses seed 20261020. The control's three-layer weight matrices and resident embedding are reused by X5 group A; X5 group B matrices are independently generated. X5 normalization and step-embedding side tables are generated for the six-layer grouped execution. All weights are synthetic INT4 with signed Q0.15 scales per 8×64 tile; there is no trained checkpoint.

| Case | Runtime path | KV cache | Per-forward-pass traffic |
|---|---|---:|---|
| `ctrl_resident` | Three-layer SOL5 resident path, four loops, FFN 1024 | 3 used layers; 104,448 B | No streamed core PI or random SD reads |
| `x5_pingpong` | Two distinct streamed three-layer cores; loops `[2,2]`; one active buffer | 6 layers; 208,896 B | 6,786,048 B PI, six layer-record transfers |
| `x5_pingpong_sd8` | Same X5 schedule | 6 layers; 208,896 B | Same PI plus eight random 512-byte SD reads before PI starts |

The exact X5 KV allocation is 196,608 B of K/V bytes (6 layers × 2 KV heads × 128 positions × 64 dimensions × 2 arrays), plus 12,288 B of FP32 K/V scales. The control uses half those cache bytes. The ROM's telemetry counters normalize aggregate PI and SD traffic over 128 model passes (127 prompt passes plus one decode pass); generated-token timing includes the decode pass's eight SD reads in the SD case. SD reads use `cart_card_rd_dram` into a 16-byte-aligned buffer, with cart/card initialization and the read-only LBA0 geometry guard first. Random LBAs are within inclusive range 8192–524288. Read data is checksummed only and does not feed logits. No SD writes are issued.

The X5 stream starts one asynchronous PI DMA per layer into disjoint slices of a single three-layer group buffer. DragonFS's KSEG1 source alias is converted to the physical ROM address before asynchronous DMA, following the corrected path in `benchmarks/n64/sol5_stream_ffn/main.c`; the held-out runner validates the source range against the ROM domain and cart limit. It waits at the next layer boundary, computes that layer while the following layer transfers, then reuses the populated group for the second loop. It switches to group B only after group A's two loops. This is one active buffer, not double buffering. The six per-layer transfers total 6,786,048 B per model pass. The simulator prices 7,108,992 B/pass and a 3,554,496 B active bank under its INT4 parameter convention; the ROM's packed layer records are 1,131,008 B each, with each three-layer asset 3,393,088 B including its 64-byte directory. This 322,944 B/pass (4.5%) storage-accounting difference is recorded in the plan extensions; the simulator was not changed and no padding was added. The per-layer prefetch order and one-buffer schedule match the simulator's priced schedule.

## RDRAM and cart layout

The simulator predicts RDRAM high-water of 6,498,368 B for control and 6,824,704 B for both X5 cases, below the 7,597,480 B safety limit. These are simulator projections, not physical measurements. The X5 runtime allocates one 3,393,088 B group buffer and a 2,148,416 B resident X5 embedding/head/RoPE pack; the six-layer K/V cache costs 208,896 B as detailed above. Actual high-water remains to be checked by HIL, and the strict verifier rejects any run above the safety limit.

The ROM image is 14,778,368 B at cart ROM base `0x10000000`, occupying `[268435456, 283213824)` in cart address coordinates. The SC64 ROM/cart capacity is `0x03FE0000` (66,977,792 B), giving an exclusive cart address limit of `335413248` (`0x13FE0000`). All code, filesystem data, and the ranges below are contained in that image; no separate expert or weight bank is allocated.

| ROM asset | Cart address range, end exclusive | Bytes |
|---|---:|---:|
| Prompt | `[268719760, 268720036)` | 276 |
| Resident control weights | `[268720528, 274275216)` | 5,554,688 |
| X5 core A | `[274275472, 277668560)` | 3,393,088 |
| X5 core B | `[277669008, 281062096)` | 3,393,088 |
| X5 resident embedding/head/RoPE | `[281062544, 283210960)` | 2,148,416 |

The telemetry SRAM uses the distinct PI save window at `0x08000000`; no ROM asset occupies that window. The builder checks the ROM image against the SC64 cart limit.

## Build and host evidence

- Build directory: `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build10_20261019`
- Source revision used: `a9b82a353aca12f1e0d4b72f09f924bb5e3ed504`
- Build ID: `t64rom1:x5387f9c2ec0edec39764a`
- ROM SHA-256: `1e96c1db55ea9103b7d26c62eadb51bcbb15495100017617aaa271854cc63284`
- ELF SHA-256: `0c063c4b26c114e31b31eae9b05866733314750fe6e5c2ab9149e92f94d08371`
- Native build: `N64_INST=/Users/tech/.local/share/n64-toolchain`; ROM and ELF compiled successfully. The build emitted unused-helper warnings from the shared telemetry source and libdragon reported that its 20-character title field truncated the ROM title.
- CPU host oracle: control generated token 2466 / logits CRC32 `f296bd83`; X5 and X5-SD generated token 2904 / logits CRC32 `59716233`. The ROM checks each of the three repetitions against those host values.
- Host tests: `TMPDIR=/Volumes/NVM/Tensor64_work/test-tmp python3 -m unittest experiments.t64_quality.test_heldout_x5_pingpong_v1 -v` — **6 passed**. `py_compile` passed for the builder, runner, verifier, and test. `zhash -r` / `zhash -c` independently hashed and verified the build directory; its ROM digest matched the manifest.
- Candidate plan: three rows were parsed and priced by the current simulator, with RDRAM projections above. Its optional `trainer_expressibility_smoke` could not run because the configured Python has no PyTorch (`ModuleNotFoundError: torch`); only that unrelated smoke was skipped for the plan acceptance run. Trainer field semantics were read directly from `t64cs_hybrid.py`. The candidate plan and stage table were not otherwise modified.

## HIL handoff

The ROM sets and reads back DOM1 `LAT/PWD/PGS/RLS=5/5/15/1` after DFS initialization. `main()` installs crash recovery on its first executable line; the task-local Makefile links `crash_recovery.o` and `sc64aux.o` and wraps `debug_assert_func_f`. The physical runner uses `sc64_session`, `GuestCrash` handling through `wait_for_guest_save`, `stdin=PIPE` for `sc64deployer`, a 1200-second maximum session, and then the strict CRC-bound offline verifier.

Exact owner-run HIL command (not run in this task):

```sh
python3 scripts/run_heldout_x5_pingpong_v1_physical.py --build /Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build10_20261019 --output /Volumes/NVM/Tensor64_work/heldout_x5_pingpong_hil_20261019 --wait-lock 300 --session-limit 1200
```

HIL must report generated-token milliseconds, stage ticks, PI bytes/token and effective issue-to-fence MB/s, PI wait, SD reads/token, and measured RDRAM high-water. No physical timing, physical PI rate, or physical memory high-water is claimed here.

## v2 (SOL5 base)

State: **ROM and host checks complete; physical HIL not run.** This build uses the exact SOL5 core base at `8e7337057853f83fef50a248f608a7dc95309652` and its `profile_core` timing boundaries from `scripts/build_sol5_pipeline_v1.py`. It links `benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S` as the GEMV overlay, with the SOL5 default fused RMSNorm+quant kernel, standalone quant path, cached ACT GEMV, no batched linears, and prepared CPU SwiGLU. Its `E2E_STAGES` stage set matches the 15-stage `video_cached_wait_build1` base. The three cases remain in one ROM/session and are interleaved for three repetitions each.

The task-local `stream_group` and `prepare_layer` hooks carry the existing X5 schedule: group A's three distinct layers execute twice before group B's three distinct layers execute twice; each group's first loop loads each layer once into disjoint slices of one active buffer and prefetches the next layer while computing the current one; the second loop reuses the populated group. `dfs_rom_addr()` KSEG1 aliases are converted to physical ROM addresses before `dma_read_async`. Each streamed decoded token logs 12 layer-boundary rows, including two cold group starts, the six first-loop DMA/fence windows and six second-loop reuse boundaries. Per-case traffic is still accounted over 127 prompt passes and one decode pass. The SD case performs eight read-only random sector reads before each model pass and checksums them without affecting outputs.

The v2 verifier also enforces the `SOL5_CONTRACT` row, the SOL5 video heartbeat, the exact 15-stage `E2E_STAGES` set, matching `SOL5_ACCOUNT` compute totals, and all 12 decode layer boundaries, in addition to the v1 CRC, PI/SD, DOM1, and RDRAM checks. `SOL5_ACCOUNT` reports the compute interval; `E2E_TOK` reports wall time including token-start SD reads in the SD case. This preserves a separate accounting of the simulator's compute and I/O quantities.

The candidate geometry and schedule did not change, so the existing plan remains the same three `--candidates` cases; its extensions now bind all cases to `video_cached_wait_build1`, `profile_core`, the cached-wait overlay, and the manifest's CPU SwiGLU/no-batching choices. It is accepted by `codesign/tools/capacity_candidates_v1.py` as three rows. The optional trainer expressibility smoke was skipped because the configured Python has no `torch`; the capacity pricing and candidate validation completed. Simulator RDRAM projections remain 6,498,368 B for control and 6,824,704 B for both X5 cases, below the 7,597,480 B safety threshold. These remain projections pending physical measurement.

| Item | v2 result |
|---|---|
| Build directory | `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build20_20261019` |
| Source core ref | `8e7337057853f83fef50a248f608a7dc95309652` |
| Build ID | `t64rom1:x5a1f5d8445f9b83bb0178` |
| ROM SHA-256 | `6e31230bd330f7123c8d4eb4741de9ec997da818e5937bd2194ddf5b0dd15f28` |
| ELF SHA-256 | `64d812120d51f269cdd921cee705b19d4daa3fab64c5011f6921e5c7563bebfe` |
| ROM bytes | 14,778,368 |
| CPU host oracle | control 2466 / `f296bd83`; X5 and X5-SD 2904 / `59716233` |
| Host tests | 9 passed; builder/verifier syntax check passed |
| Bulk integrity | `zhash -r` / `zhash -c`: 66 files, 85,677,556 bytes, all verified; ROM digest matches manifest |

The v2 cart layout stays inside the ROM image `[268435456, 283213824)` and the SC64 limit `0x13FE0000`. Assets: prompt `[268715376,268715652)` (276 B); resident control `[268716144,274270832)` (5,554,688 B); group A `[274271088,277664176)` (3,393,088 B); group B `[277664624,281057712)` (3,393,088 B); resident embedding/head/RoPE `[281058160,283206576)` (2,148,416 B). The one active X5 group buffer is 3,393,088 B; six per-layer transfers total 6,786,048 B per forward pass. Telemetry uses the separate PI SRAM window `0x08000000`; it does not overlap cart ROM SDRAM.

Native N64 build succeeded with `N64_INST=/Users/tech/.local/share/n64-toolchain` (GCC 16.2.0). It emitted unused-function warnings from the shared telemetry module and the libdragon title truncation warning. The build manifest binds the patched SOL5 core, cached-wait overlay, copied task-local X5 hooks, runtime assets, and verifier/runner source hashes. No console, cartridge, USB, serial, or SD operation was performed.

Exact owner-run HIL command (not run in this task):

```sh
python3 scripts/run_heldout_x5_pingpong_v2_physical.py --build /Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build20_20261019 --output /Volumes/NVM/Tensor64_work/heldout_x5_pingpong_hil_v2_20261019 --wait-lock 300 --session-limit 1200
```

The runner uses `sc64_session`, treats `GuestCrash` as fatal, keeps `sc64deployer` stdin piped, caps the session at 1200 seconds, and runs the strict v2 verifier after capture. HIL must report per-case decoded-token milliseconds, the SOL5 stage/account rows, PI bytes/token and effective issue-to-fence MB/s, PI wait, SD reads/token, and measured RDRAM high-water. No physical timing or measured RDRAM high-water is claimed here.

## v2.1 (USB progress, reps per session)

Why: v2 (ROM `6e31230b`) hit the 1120 s guest budget with no DONE and no CRASH/ERROR; SRAM telemetry is written only at the end, so slow and hung looked identical. Sources committed in `810e4c6` (built from that tree; build tool did not require a clean tree). Build 21, 1 rep, host-only: no console, cart, USB, serial or SD access.

What changed (and nothing else):
- `main.c`: `debugf` USB lines (not SRAM telemetry): `X5P,case=,rep=,phase=start|end,ticks=` at each case start/end (in `main`, around `run_case`), and `X5P,case=,rep=,pass=,ticks=,pi_wait_ticks=,pi_bytes=` after every 16th prefill pass (16..112 of 127) and after the decode token. All are emitted between `e_step` calls and outside `t0`..`t1` (the decode-token one is after `t1` and the E2E_TOK/stage logs). `pi_wait_ticks`/`pi_bytes` are the existing cumulative per-case counters.
- Repetition count is `T64_X5_REPS` (default 3 in `main.c`), set by the builder (`--reps N`, 1..9) via a `#define` in the generated `heldout_x5_expected.h` (so it is bound into the ROM fingerprint); the loop, the expected-value rep bound and `sol5_video_progress` (display only) use it. Manifest `repetitions_per_case` = N.
- Verifier: expects `3 x repetitions_per_case` token/stage/account/I/O rows from the manifest, and the token rows in rep-major interleaved order (`ctrl, x5, x5_sd8` per rep). Runner: echoes guest lines as before, now raises on a guest line starting `ERROR,` (or `STATUS,...failed`) and `GuestCrash` on any line containing `CRASH`; `sc64_session`, stdin=PIPE, session limit <= 1200 s unchanged; receipt records `repetitions_per_case`.
- Unchanged: plan, weights, seeds, schedule, oracle values (same token/CRC), stage accounting, layer-boundary telemetry, SD reads, PI timing. The frozen prediction (6eb8f78) applies to per-token decode as before. Only added work is USB `debugf` between steps (it does add wall time to prefill/case boundaries but sits outside the timed decode window and the SD/PI/stage counters of the decode token).

Build 21 (`--reps 1`): `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build21_reps1_20261019`

| Item | Value |
|---|---|
| Build ID | `t64rom1:x5d5b7638b01dc46484b77` |
| ROM SHA-256 | `284059dfc89c8aeb5efaccf93e5b5072e70bfa1a2dd24a2525fd674df13f57fc` |
| ELF SHA-256 | `bf3c2cad3c03cbf05b4de99e1060bbbcf2c98bcc503d6fc3449111e955825426` |
| repetitions_per_case | 1 (3 cases total) |
| Host tests | `python3 -m unittest experiments.t64_quality.test_heldout_x5_pingpong_v2`: 16 passed (adds 1-rep verifier run, reps-mismatch rejection, X5P/reps source checks) |

Exact owner-run HIL command (not run in this task):

```sh
python3 scripts/run_heldout_x5_pingpong_v2_physical.py --build /Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build21_reps1_20261019 --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v2/captures/20261019_run2_reps1 --wait-lock 300 --session-limit 1200
```

## v2.2 (named failure steps) - 2026-10-19 PDT

Source commit `4481f0b` (main.c unchanged since; MoE-only fix `b210165`). Host build + host tests only; no console, cart, USB, serial or SD touched. Task: `2026-10-19_sonnet_task_heldout_failfast_x5_moe_sd_v1.md`.

What changed (failure paths only; timed path unchanged):
- `benchmarks/n64/hardware_telemetry.c` `t64_hwtelemetry_logf`: any formatted line starting `ERROR,` or `STATUS,` is also `debugf`'d to USB (shared with the MoE ROM), so the runner's existing fail-fast sees it in seconds.
- `heldout_x5_pingpong_v2/main.c`: `X5_STEP_FAIL(step, ...)` -> `ERROR,X5_STEP,step=<name>,...` on every failure return in `load_core_directory`, `read_resident_x5`, `map_stream_layer`, `stream_group`, `stream_prepare_layer` (steps `prepare_group_layer`, `prepare_order`, `prepare_pending`, `prepare_map`, `prepare_next_dma`, `prepare_reuse_pending`), `sd_guard_and_geometry` and every `goto fail` in `run_case` (`prefill_e_step` carries i, rc, pass, active_group, prepare_visits, pending, pending_layer). The decode CRC is now computed once before the compare (still after `t1`).
- Bug diagnosis from reading: not determinable by reading alone. The patched core calls `stream_group(g)` then `prepare_layer(g,l)` per loop (`scripts/build_heldout_x5_pingpong_v2.py:211-217`), consistent with the hook's visit counting (`main.c` `stream_prepare_layer`); the first failure point in prefill is therefore one of the new named steps. Not fixed here.

Build 22 (`--reps 1`): `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build22_reps1_20261019`, build ID `t64rom1:x53519fb4f4625a58eaf08`, ROM sha256 `cfe1f0533083d0b13c2e46a0515e22710cd8df24cc76321c1c291ee7e610d148`, ELF `0accb943127fe87fc073738708906360f71d22988dfff9d9cecb3fbab2e28e86`.
- Oracle: `expected.json` identical to build 21.
- Tests: `python3 -m unittest experiments.t64_quality.test_heldout_x5_pingpong_v2`: 17 OK (adds named-step/telemetry-mirror source test).

HIL command (not run):
```sh
python3 scripts/run_heldout_x5_pingpong_v2_physical.py --build /Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build22_reps1_20261019 --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v2/captures/20261019_run3_reps1 --wait-lock 300 --session-limit 1200
```
