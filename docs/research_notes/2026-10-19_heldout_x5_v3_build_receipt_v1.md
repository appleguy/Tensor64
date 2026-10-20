# Held-out X5 v3 (3x2 groups, cheap cache maintenance, ring prefetch) build receipt

Date: 2026-10-19 (PDT). State: **ROM and host checks complete; physical HIL not run.** Build and host tests only: no console, cart, USB, serial or SD access. Task: `2026-10-19_sonnet_task_heldout_x5_v3_rom_v1.md`. Evidence class: host build and host tests (no physical, emulator or simulated timing claimed).

## What it is
One ROM, four cases, same protocol as b24 (127 prefill steps + 1 decoded token, `--reps 1`). The math (oracle) is identical across the three streamed cases; only data movement differs.

| Case | Grouping | Schedule policy | Cache maintenance | Slots |
|---|---|---|---|---|
| `ctrl_resident` | 3 layers x 4 loops resident | none | b24 unchanged | n/a |
| `x5g3` | 3 groups x 2 layers x 2 loops (12 layer-passes) | `group_depth1`: issue L0 at group start; at a pass-0 layer start fence, invalidate, map, then issue the next layer of the group; no cross-group prefetch | b24 calls: `data_cache_hit_writeback_invalidate` of the layer before each DMA, `data_cache_hit_invalidate` of the layer after the fence | 2 |
| `x5g3_cr` | same | same | `cpu_read_ranges`: one writeback+invalidate of all slot memory at allocation (outside timing), no pre-DMA op, after each fence invalidate only `[cpu_off, layer_bytes)` | 2 |
| `x5g3_ring_cr` | same | `ring`: queue = layers in first-use order across groups and tokens, load k to slot k mod 3, slot free once load k-3 finished its last pass, poll at every layer-pass start / after each fence / at the new token-end hook, fence at pass-0 start if the load is incomplete, exactly one DMA in flight | `cpu_read_ranges` | 3 |

Same 6 physical layers and generators as b24 (seed 20261019; group B seed +1): group g holds physical layers 2g and 2g+1. The 12 step embeds are the same b24 array, re-indexed `g*4 + r*2 + l` (group, loop, layer); each 1,131,008 B layer record carries its 2 step embeds. Layer bytes unchanged (1,131,008 B); per-pass PI bytes 6,786,048 B (6 transfers); per 128 passes 768 transfers = 768 x 1,131,008 = 868,614,144 B.

Policy details worth knowing for analysis:
- Ring `poll` also finishes a DMA that the hardware has already completed (PI_STATUS idle, no wait) before deciding whether to issue; so `pi_window_ticks` (issue to fence) for ring includes the time between completion and the next poll, and `wait_ticks` can be 0. `x5g3`/`x5g3_cr` fence exactly as b24 (no early detection).
- The queue is capped at 6 x 128 loads, so the ring never prefetches past the decoded token; `transfers == 768` for all three streamed cases.
- Token-end hook (core patch `be->token_end`): after the last layer-pass of every step (prefill and decode), before `s->pos++` and the final norm/head; it retires the final pass and polls. It is a no-op check for `group_depth1`.
- `cart_init()` is kept (same PI/cart state as b24) but SD init and SD reads are dropped; there are no SD cases in v3.

## Commits
- Sources: `6c2e3ce` (this task; builder refuses dirty sources, so the ROM is built from exactly that tree).
- Receipt: see the commit that adds this file.
- Core base unchanged: pinned `8e73370` plus the v3 patches (3 groups, `token_end`); telemetry and crash recovery are the live versions.

## Build
- Build dir: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v3/build_v3_r1` (`--reps 1`)
- Build ID `t64rom1:x57a404179f11f0a21d567`
- ROM sha256 `9609f3595bbece4fd0cba250a001b69670a37dac2032c17547913d0af5ad8d47` (14,778,368 B)
- ELF sha256 `c40044eaecf5ea92fdb9397849ca571678a24f67671194649892dfbf574bf5d9`
- Staged copies verified byte-identical to the live `hardware_telemetry.c`, `crash_recovery.[ch]`, `sc64aux.[ch]` (the b24 ae9f138 lesson); `zhash -r` of the build dir listed in the manifest hashes.
- Host oracle (same copied `e2e_core.c`): `ctrl_resident` token 2466 / CRC `f296bd83` (identical to b24, so the patched core still reproduces the control); `x5g3`, `x5g3_cr`, `x5g3_ring_cr` token 1441 / CRC `5cd33d22` (3x2x2 order; differs from b24's 2904 / `59716233` because the grouping and step-embed indexing changed).
- Build warnings: only the unused-helper warnings from shared telemetry/core and the libdragon 20-character title truncation.

## Layer bytes and slot layout
- Layer record 1,131,008 B (64-byte aligned); core files `x5g3_core_{a,b,c}.bin` = 64 B header (`T64X5G02`, 2 layers) + 2 records = 2,262,080 B each; resident pack 2,148,416 B (unchanged).
- Cart layout (end exclusive): prompt `[268710016,268710292)`, control `[268710784,274265472)`, resident `[274265728,276414144)`, core A `[276414592,278676672)`, core B `[278677120,280939200)`, core C `[280939648,283201728)`. Image ends at 283,213,824 < cart limit 335,413,248; SRAM telemetry window `0x08000000` is separate.
- Depth-1 cases: 2 slots x 1,131,008 B (slot = layer within group; 2,262,016 B). Ring: 3 slots x 1,131,008 B (3,393,024 B; the same RDRAM as b24's 3,393,088 B buffer). Slot s starts at `s * 1,131,008`.

## CPU-read range audit (what `cpu_read_ranges` invalidates)
Per layer record the CPU reads only the tail `[cpu_off, layer_bytes)` where `cpu_off` = the aligned end of the 7 matrices' codes+scales (computed by `layer_cpu_off()`, identical arithmetic to `map_stream_layer`): `attn_norm` (2,048 B), `ffn_norm` (2,048 B) and the two step embeds (2 x 2,048 B), read by `map_stream_layer` as big-endian floats (about 8 KiB per layer). Everything else is RSP-only: `e_mat.codes` and `e_mat.scales` for wq/wk/wv/wo/wg/wu/wd are only passed to the RSP via `phys24()` in `rsp_gemv`; the CPU `cpu_gemv`/`e_code`/`e_scale_q15` paths are not used by the RSP backend, and the embedding/head (`e_code`/`e_scale_q15` in `e_step`) lives in the resident pack, not in a slot. No CPU write to slot memory exists, so after the one allocation-time writeback+invalidate no dirty line can be in a slot and the pre-DMA op is unnecessary. The scales are RSP-only here, so no scale range is invalidated. Epilogue/quant code reads `q6`/activation buffers, not slot memory.

## Instrumentation (inside the timed window; counter reads only)
Per case, `X5_CASE_IO`: `transfers`, `pi_bytes`, `pi_window_ticks` (issue-to-fence), `pi_wait_ticks`, `pre_dma_cache_ticks`, `post_fence_cache_ticks`, `map_ticks`, `polls_issued` (ring: loads issued from a poll), `max_dma_in_flight` (must be 1), `rdram_highwater_bytes`. Per-layer boundary records for the decoded token are buffered in RAM and printed after `t1` (fields add `pre_cache_ticks`, `post_cache_ticks`, `map_ticks`). SOL5 stage accounting and `unattributed_ticks` are exactly b24's (hook/poll/map time lands in `unattributed_ticks`, as in b24).

## Guards
- RDRAM: b24 high-water was 6,591,584 B (ctrl) and 6,578,408 B (X5). Analytic v3: control unchanged; `x5g3_ring_cr` buffer is 64 B smaller than b24's, static data +~0.7 KiB (`stream_context` 656 B) -0.5 KiB (`sd_buffer` removed); depth-1 cases about 1.13 MB lower. All well under b24 + 64 KiB (6,657,120) and 7,597,480; the strict verifier fails any case above min of the two. Actual high-water per case is measured on HIL.
- I-cache alias `attention:lrintf`: no overlap (0 lines; `attention` 0x800135c0 size 2228, `lrintf` 0x80000870 size 228; `icache_alias_check.txt`, embedded in the manifest). `audit_icache_hotset.py` output saved as `icache_hotset_audit.txt` (sha in manifest): call-edge conflicts reported are `attention`/`memset` (8 lines) and `lrintf`/`t64_norm_quant` (5 lines); the build did not gate on these (the build gate is the specified attention:lrintf pair).
- Crash recovery: `t64_crash_recovery_install()` is the first statement of `main()`; Makefile links `crash_recovery.o` + `sc64aux.o` and wraps `debug_assert_func_f`; the ERROR/STATUS mirror to USB is in the live telemetry.
- Telemetry SRAM budget: capacity about 31.9 KB payload; this ROM writes roughly 4 x 1 KB plus 3 x 12 boundary lines (about 0.3 KB each), about 17 KB; the strict verifier fails on `T64HW,TRUNCATED`.
- Session wall time estimate from b24 (ctrl 51 s, X5 about 110 s per case): 51 + 3 x 110 + 4 x 5 s start wait + upload/capture about 30 s = about 430 s, well under 900 s (runner default `--session-limit 900`).

## Tests
`python3 -m unittest experiments.t64_quality.test_heldout_x5_pingpong_v3` -> **16 passed**: core transform (3 groups, token_end hook placement), main.c policy/cache/crash-recovery/first-line/boundary-after-t1 source checks, Makefile links, deterministic inputs + layer sizes + step-embed placement `g*4+r*2+l` against the oracle blob, a **synthetic ring-schedule test** (`test_ring_sched.c` compiled with the host cc: runs the same `x5_ring_sched.h` decisions as `main.c` under random DMA latencies for 6 steps; asserts a slot is never overwritten before its previous layer's last pass, loads stay in order, every layer's load is complete at its pass-0 start, exactly one DMA in flight, 36 loads), the slot rule unit test, and strict-verifier tests (clean 4-case accept, wrong CRC, `max_dma_in_flight` 2, `pi_bytes != transfers x layer bytes`, missing case, pre-DMA op in a `cr` case, RDRAM over the b24 guard, missing boundary, truncated log).

## HIL command (owner/co-design lane runs it under the SC64 lock; not run here)
```sh
python3 scripts/run_heldout_x5_pingpong_v3_physical.py --build /Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v3/build_v3_r1 --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v3/captures/<session> --wait-lock 300 --session-limit 900
```
The runner uses `sc64_session`, fails fast on `ERROR,`/`CRASH` USB lines, then the strict v3 verifier (bit-exact per decoded token, `max_dma_in_flight == 1`, `pi_bytes` = transfers x layer bytes, all four cases).

## Limits
Nothing here is a timing result. The ring's benefit depends on the hardware-completion polling and on how much PI/RDRAM contention the RSP adds, which only the physical run shows. The simulator plan file `codesign/tools/heldout_x5_pingpong_plan_v1.json` was not changed or bound (the capacity simulator is being changed by another worker); the manifest records `simulator_plan: none bound`.
