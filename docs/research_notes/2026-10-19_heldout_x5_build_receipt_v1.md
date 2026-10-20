# Held-out X5 ping-pong ROM build receipt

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
