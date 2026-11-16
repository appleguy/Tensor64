# D640 8K real-weights ROM: Ares per-function CPU profile (b-ecz.3)

Measured in headless Ares (`T64_CPU_PROFILE`, commit `b21f5349` on `/Volumes/NVM/AI_Coding_Projects/third-party/ares`, `t64-rsp-profiler`) running the Ares-capable build of the real `ckpt_step_17172` D640 E10 ROM (`/Volumes/NVM/Tensor64-Private/working/b-ecz4/build_ares_prof4/g5l2/x5v6_g5l2.z64`, build ID `t64rom1:x5v6g5l2realmoe10f576f893497a57da99ace9`).

- **Clocks**: VR4300 CPU pipeline `93,750,000 Hz` (all `ms` below); CP0 `Count` (`TICKS_READ()`) `46,875,000 Hz` (half CPU clock).
- **Sampler**: PC histogram sampled every `1,009` CPU cycles; total `16,913,407` samples across `17,065,627,663` CPU cycles (`182,033.362 ms`), mapped to `x5v6_g5l2.elf` via [analyze_cpu_profile.py](file:///Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/t64-ares-cpu-prof/codesign/tick_e2e/analyze_cpu_profile.py).
- **Guest workload & verification (`p5_steady`, `X5V6_EMU=1`)**: `124` prefill steps (`PI_FAST=0`, `DOM1 PWD=5, RLS=1`) + `4` timed decode tokens (`PI_FAST=1`, `DOM1 PWD=4, RLS=0`), `STATUS,heldout_x5_v6,passed`, `T64BENCH,X5V6_DONE,1`, all 4 token IDs `[22, 270, 22, 22]` and logits CRCs `[ed3ae1f3, f61744ad, 14d81cfb, e1740744]` matched `expected.json`. Timed decode latency in Ares (`STEADY`): `tok0=893.475 ms`, `tok1=878.109 ms`, `tok2=879.342 ms`, `tok3=880.896 ms` (`steady_ms=878.726 ms`).
- **Active inference vs idle**: `wait_ms` (`44,125.545 ms`) accounts for the `5,000 ms` boot delay plus the post-`DONE` idle loop before Ares closed. Excluding `wait_ms` leaves **`12,928,857,824` active CPU cycles (`137,907.817 ms`, or `1,077.405 ms/step` across `128` steps)** — matching `X5P` `end - start` (`6,451,116,075` CP0 ticks = `137,623.810 ms`) to `0.2%` (`284 ms` boot/`dfs_init`/telemetry flush).

## Summary by functional bucket (active CPU, 128 steps)

| Bucket | Cycles | Share (active) | Total ms | ms/step (÷128) | Kind |
|---|---:|---:|---:|---:|---|
| RSP wait/sync spin (`__rsp_check_assert`, `rspq_syncpoint_wait`, `rspq_wait`, `rsp_sync`) | 4,198,608,422 | 32.47% | 44,785.157 | 349.884 | MEASURED-ares |
| Model CPU compute (`lrintf`, `t64_swiglu`, `attention`, `gemv_with_quant`, `t64_norm_quant`, `e_step`, `t64_quantize_act`, `linear`, `g3_read_input`, `t64_kv_store`, `sqrtf`, etc.) | 3,879,973,285 | 30.01% | 41,386.382 | 323.331 | MEASURED-ares |
| PI chain / DMA poll & IRQ (`w7_chain_poll`, `stream_prepare_layer`, `chain_quiesce`, `enable/disable_interrupts`, `inthandler`, `dma_read`, `io_write`, `p5_pi_isr`, `__MI_handler`, etc.) | 3,524,915,266 | 27.26% | 37,599.096 | 293.743 | MEASURED-ares |
| *— inside `stream_prepare_layer`: `map_stream_layer` (`X5_CASE_IO.map_ticks = 69,344,999`)* | *138,689,998* | *1.07%* | *1,479.360* | *11.557* | ESTIMATED |
| *— inside `stream_prepare_layer`: `while (chain.finalized <= k)` PI-wait spin (remainder)* | *699,505,473* | *5.41%* | *7,461.392* | *58.292* | ESTIMATED |
| RSP command dispatch (`rsp_gemv`, `rsp_key`, `rsp_val`, `rspq_flush`, `rspq_syncpoint_new`, `rspq_sp_interrupt`, `<rsp_imem_alias>`) | 746,502,596 | 5.77% | 7,962.694 | 62.209 | MEASURED-ares |
| MoE router on CPU (`g3_trained_route.constprop.0`, 2 instances) | 310,049,556 | 2.40% | 3,307.195 | 25.837 | MEASURED-ares |
| Telemetry / stdlib / UI / boot / misc (`memset`, `t64_crc32_be_floats`, `trace_crc`, `draw_rect`, `run_case`, `<ipl3_dmem_boot>`, etc.) | 174,203,850 | 1.35% | 1,858.174 | 14.517 | MEASURED-ares |
| Cache maintenance (`data_cache_hit_writeback`, `data_cache_hit_invalidate`, `data_cache_hit_writeback_invalidate`) | 94,604,849 | 0.73% | 1,009.118 | 7.884 | MEASURED-ares |
| **Active CPU total (excl. `wait_ms`)** | **12,928,857,824** | **100.00%** | **137,907.817** | **1,077.405** | MEASURED-ares |
| `wait_ms` (boot `5,000 ms` + post-`DONE` idle) | 4,136,769,839 | (24.24% tot) | 44,125.545 | - | MEASURED-ares |

## Per-function CPU time table (`93.75 MHz`)

| Function | ELF Addr | Samples | Cycles | Share (total) | Share (active) | Total ms | ms/step (÷128) | Role | Kind |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `wait_ms` | `0x8002a160` | 4,099,871 | 4,136,769,839 | 24.24% | - | 44,125.545 | - | Boot + post-DONE idle spin | MEASURED-ares |
| `__rsp_check_assert` | `0x8003bc40` | 3,080,741 | 3,108,467,669 | 18.21% | 24.04% | 33,156.988 | 259.039 | RSP wait poll (`SP_STATUS`/`SP_PC` MMIO) | MEASURED-ares |
| `w7_chain_poll.constprop.0` | `0x800185c0` | 1,375,377 | 1,387,755,393 | 8.13% | 10.73% | 14,802.724 | 115.646 | PI ring/chain poll | MEASURED-ares |
| `lrintf` | `0x80000870` | 1,121,778 | 1,131,874,002 | 6.63% | 8.75% | 12,073.323 | 94.323 | Float→int rounding in quant/norm | MEASURED-ares |
| `rspq_syncpoint_wait` | `0x80041540` | 1,070,343 | 1,079,976,087 | 6.33% | 8.35% | 11,519.745 | 89.998 | RSP syncpoint poll loop | MEASURED-ares |
| `stream_prepare_layer` | `0x8001a320` | 830,719 | 838,195,471 | 4.91% | 6.48% | 8,940.752 | 69.850 | PI-wait fence (~58.3 ms) + `map_stream_layer` (~11.6 ms) | MEASURED-ares |
| `t64_swiglu` | `0x80023540` | 614,457 | 619,987,113 | 3.63% | 4.80% | 6,613.196 | 51.666 | Shared+expert SwiGLU on CPU | MEASURED-ares |
| `enable_interrupts` | `0x8002ae20` | 561,286 | 566,337,574 | 3.32% | 4.38% | 6,040.934 | 47.195 | IRQ guard inside `chain_poll_guarded` | MEASURED-ares |
| `attention` | `0x80021800` | 512,348 | 516,959,132 | 3.03% | 4.00% | 5,514.231 | 43.080 | Attention orchestration + softmax/CPU ops | MEASURED-ares |
| `rsp_gemv` | `0x80019440` | 462,689 | 466,853,201 | 2.74% | 3.61% | 4,979.767 | 38.904 | RSP GEMV command enqueue/prep | MEASURED-ares |
| `gemv_with_quant` | `0x80022700` | 454,767 | 458,859,903 | 2.69% | 3.55% | 4,894.506 | 38.238 | CPU dequant/scale epilogue (`q6`→`float`) | MEASURED-ares |
| `t64_norm_quant` | `0x80023120` | 442,077 | 446,055,693 | 2.61% | 3.45% | 4,757.927 | 37.171 | RMSNorm + activation quant | MEASURED-ares |
| `e_step` | `0x800246c0` | 405,720 | 409,371,480 | 2.40% | 3.17% | 4,366.629 | 34.114 | Layer loop, residuals, glue | MEASURED-ares |
| `disable_interrupts` | `0x8002ade0` | 346,674 | 349,794,066 | 2.05% | 2.71% | 3,731.137 | 29.150 | IRQ guard inside `chain_poll_guarded` | MEASURED-ares |
| `chain_quiesce` | `0x800187e0` | 324,044 | 326,960,396 | 1.92% | 2.53% | 3,487.578 | 27.247 | PI chain drain between groups/logs | MEASURED-ares |
| `g3_trained_route.constprop.0` | `0x80021100` | 304,936 | 307,680,424 | 1.80% | 2.38% | 3,281.925 | 25.640 | MoE router GEMV + softmax on CPU | MEASURED-ares |
| `t64_quantize_act` | `0x80022c60` | 266,833 | 269,234,497 | 1.58% | 2.08% | 2,871.835 | 22.436 | Standalone activation quantization | MEASURED-ares |
| `rsp_key` | `0x80016fe0` | 207,410 | 209,276,690 | 1.23% | 1.62% | 2,232.285 | 17.440 | RSP attention key-dot dispatch | MEASURED-ares |
| `memset` | `0x80009d28` | 108,832 | 109,811,488 | 0.64% | 0.85% | 1,171.323 | 9.151 | Buffer zeroing (tail/logits/state) | MEASURED-ares |
| `data_cache_hit_writeback` | `0x80029e60` | 73,003 | 73,660,027 | 0.43% | 0.57% | 785.707 | 6.138 | D-cache writeback before RSP/DMA | MEASURED-ares |
| `rsp_val` | `0x800174e0` | 46,948 | 47,370,532 | 0.28% | 0.37% | 505.286 | 3.948 | RSP attention value-accum dispatch | MEASURED-ares |
| `inthandler` | `0x80000480` | 19,979 | 20,158,811 | 0.12% | 0.16% | 215.027 | 1.680 | Exception/IRQ vector entry | MEASURED-ares |
| `data_cache_hit_invalidate` | `0x80029ec0` | 19,586 | 19,762,274 | 0.12% | 0.15% | 210.798 | 1.647 | Post-DMA D-cache invalidation | MEASURED-ares |
| `t64_kv_store` | `0x800240e0` | 17,582 | 17,740,238 | 0.10% | 0.14% | 189.229 | 1.478 | KV cache writeback | MEASURED-ares |
| `<rsp_imem_alias>` | `-` | 9,839 | 9,927,551 | 0.06% | 0.08% | 105.894 | 0.827 | Uncached RSP IMEM alias read in `rspq` | MEASURED-ares |
| `t64_crc32_be_floats` | `0x800243c0` | 9,517 | 9,602,653 | 0.06% | 0.07% | 102.428 | 0.800 | Logits CRC (4 decode tokens only) | MEASURED-ares |
| `dma_read` | `0x8003e040` | 9,420 | 9,504,780 | 0.06% | 0.07% | 101.384 | 0.792 | PI DMA initiation helper | MEASURED-ares |
| `trace_crc.isra.0` | `0x800165c0` | 8,678 | 8,756,102 | 0.05% | 0.07% | 93.398 | 0.730 | Event trace CRC | MEASURED-ares |
| `draw_rect` | `0x80028260` | 8,181 | 8,254,629 | 0.05% | 0.06% | 88.049 | 0.688 | On-screen status progress bar | MEASURED-ares |
| `rspq_wait` | `0x800416a0` | 8,016 | 8,088,144 | 0.05% | 0.06% | 86.274 | 0.674 | Full RSP queue drain | MEASURED-ares |
| `__MI_handler` | `0x8002a220` | 7,578 | 7,646,202 | 0.04% | 0.06% | 81.559 | 0.637 | MI interrupt dispatch (`PI`/`SP`/`VI`) | MEASURED-ares |
| `run_case.constprop.0` | `0x8001bb40` | 5,987 | 6,040,883 | 0.04% | 0.05% | 64.436 | 0.503 | Case harness, asset load, verification | MEASURED-ares |
| `x5_pi_fast_set` | `0x80016400` | 5,741 | 5,792,669 | 0.03% | 0.04% | 61.788 | 0.483 | PI DOM1 register toggle | MEASURED-ares |
| `rspq_flush` | `0x80040d40` | 5,470 | 5,519,230 | 0.03% | 0.04% | 58.872 | 0.460 | RSP queue submit | MEASURED-ares |
| `linear` | `0x80022f40` | 5,118 | 5,164,062 | 0.03% | 0.04% | 55.083 | 0.430 | Logits head (`g3_rank_head`, 4 decode tokens only) | MEASURED-ares |
| `g3_read_input` | `0x80018b00` | 4,685 | 4,727,165 | 0.03% | 0.04% | 50.423 | 0.394 | Input embedding row DMA + cache hit | MEASURED-ares |
| *(remaining 130 symbols)* | `-` | 57,177 | 57,691,593 | 0.34% | 0.45% | 615.377 | 4.808 | `p5_pi_isr`, `io_write`, `get_ticks`, `rspq_syncpoint_new`, `printf`, etc. | MEASURED-ares |

Note on decode-only work (`head`): `g3_rank_head` (`head=1,089,269` CP0 ticks = `23.238 ms` in `tok1` `E2E_STAGES`) and `t64_crc32_be_floats` execute only on the `4` decode tokens, so their `÷128` step averages (`0.430 ms` in `linear`, `0.800 ms` in CRC) understate per-decode-token cost (`~23.2 ms` for `head` + final `t64_norm_quant`, `~25.6 ms` for `t64_crc32_be_floats`).

## What Ares cannot see (structural emulator gaps)

1. **SC64 PI / cartridge SDRAM wait (`553 ms/token` on console)**: Ares models idealized fixed DOM1 register timings without SC64 SDRAM arbitration/row-miss latency. In `prof4`, `PI_FAST=0` during prefill generated `1,088,959,540` CP0 ticks of `pi_wait_ticks` (`~187 ms/step`), whereas during the 4 `PI_FAST=1` decode tokens Ares PI DMA (`~781 ms` across 10 layers) finished *before* Ares compute (`878.7 ms`), leaving only `98` ticks/layer (`<0.02 ms/token`) of `wait_ticks`. On the physical console, compute is far faster (`148.6 ms` model stages), exposing `553 ms/token` of PI wait (`597.7 ms` `pi_only` + `238.1 ms` `idle` in `G3_BUSY_CHAIN`).
2. **SD card I/O (`7.3 ms/token` on console) and real Engram (`7.8 ms/token` on console)**: `p5_steady` (`X5V6_EMU=1`) skips `POL_SD8`, `sd_bringup`, `sd_token_start`, `sd_service`, and `cart_card_rd_dram` (`0` SD cycles in Ares).
3. **RDRAM / cache-miss stalls beyond Ares's model**: Ares uses a simplified fixed-cycle VR4300 pipeline and cache model rather than physical N64 RDRAM row-buffer / bus contention / cold-line stall cycles.
4. **Build difference (`build_ares_prof4` vs console ROM `14e12b4a`)**: `scripts/build_g3_stream_decoder_v1.py` gates `--g3-tile-epilogue`, `--g3-ffn-expert-overlap`, `--g3-ffn-tile`, `--g3-attention-pipeline`, `--g3-input-priority`, `--g3-ring-regions`, and `--g3-expert-slots 2` behind `--g3-sustained --g3-physical` (SC64 SD). Thus `build_ares_prof4` (`--g3-sustained-host`) executes unpipelined CPU epilogue/SwiGLU/attention (`E2E_STAGES` sum = `815.75 ms` on `tok1`, including `349.88 ms/step` of `__rsp_check_assert` + `rspq_syncpoint_wait` inside `TICK(...)` regions and `94.32 ms/step` in `lrintf`), whereas console ROM `14e12b4a` reduces `Model stages` to `148.6 ms/token`.

## Comparison with `D640_REAL_ROM_ATTRIBUTION.md` (`990.6 ms` "other", `~438 ms` residual)

Console ROM `14e12b4a` (`b-ecz4/run1_out/raw-1`) measured `1,154.3 ms/token` total: `148.6 ms` Model stages, `7.8 ms` Engram, `7.3 ms` SD job, and `990.6 ms` Other (`553 ms` PI wait + `~438 ms` uninstrumented residual). Its `G3_BUSY_CHAIN` counters measured `cpu_only = 152.3 ms`, `overlap = 166.3 ms`, `pi_only = 597.7 ms`, `idle = 238.1 ms` — showing `318.6 ms/token` of total active CPU+RSP time (`155 ms/token` more than `148.6 + 7.8 + 7.3 = 163.7 ms`).

Mapping the Ares profile (`1,077.4 ms/step` active; `878.7 ms` steady decode) onto that console split explains which functions live inside the `~438 ms` uninstrumented residual (as `ESTIMATED` console attribution, since `build_ares_prof4` lacks tile epilogue / FFN overlap and lacks SC64 RDRAM/PI stalls):

| Residual contributor (outside `E2E_STAGES`) | Ares measurement (`ms/step`) | Console (`14e12b4a`) status | Kind |
|---|---:|---|---|
| PI chain poll, IRQ guards & ISR (`w7_chain_poll`, `stream_prepare_layer` poll, `chain_quiesce`, `enable/disable_interrupts`, `inthandler`, `p5_pi_isr`, `dma_read`, `io_write`) | 282.19 | Present in `build2` ELF; spins during PI waits & chain drain (`pi_only` / `idle` / `cpu_only`) | MEASURED-ares / ESTIMATED on console |
| `g3_trained_route.constprop.0` (MoE CPU router) | 25.84 | Present in `build2` ELF (`X5V6_MOE_ROUTER_GEMV=0`); uninstrumented in `E2E_STAGES` | MEASURED-ares |
| `map_stream_layer` (`X5_CASE_IO.map_ticks`, big-endian header/pointer setup) | 11.56 | Present in `build2` (`stream_prepare_layer`); uninstrumented in `model_ticks` | ESTIMATED (from `map_ticks`) |
| `e_step` non-stage glue + `memset` | 43.26 | Present in `build2` (smaller without unpipelined CPU loops) | MEASURED-ares |
| `data_cache_hit_*` cache maintenance | 7.88 | Present in `build2`; physical RDRAM miss cost higher | MEASURED-ares |
| `rsp_gemv` / `rspq_*` dispatch & `rsp_key`/`rsp_val` CPU prep | 62.21 | Present in `build2` (`rsp_gemv`, `g3_tile_epilogue`, `rspq_*`), lower with tile/attention pipeline | MEASURED-ares |
| Telemetry, CRC, UI, misc | 5.37 | Minimal on sustained physical run (`NO_TRACE_BUFFER`) | MEASURED-ares |

**Key takeaway**: Even excluding the `349.88 ms/step` RSP spin (`__rsp_check_assert` + `rspq_syncpoint_wait`) and CPU epilogue/SwiGLU/attention that `14e12b4a`'s tile/overlap pipeline eliminates from `Model stages` (`815.75 ms` → `148.6 ms`), Ares directly exposes the uninstrumented CPU work inside the console's `~438 ms` residual: PI chain polling + IRQ guard churn (`w7_chain_poll` + `enable/disable_interrupts` + `chain_quiesce` + `stream_prepare_layer` poll), `map_stream_layer` (`~11.6 ms/step` in Ares), the uninstrumented CPU MoE router `g3_trained_route` (`~25.8 ms/step` in Ares), `e_step`/`memset` glue, D-cache invalidation/writeback (`~7.9 ms/step` in Ares), and `rspq` command dispatch.

## Reading against the console residual (t64-hw-sonnet)
- Ares CPU work that is not waiting (model CPU 323.3 + RSP command dispatch 62.2 + router 25.8 + cache 7.9 + telemetry/misc 14.5) is about 434 ms/step, which matches the ~438 ms uninstrumented console residual (D640_REAL_ROM_ATTRIBUTION.md). So the residual is most likely CPU-side compute and issue work, not hidden I/O: largest rows `lrintf` 94, `t64_swiglu` 52, `attention` 43, `gemv_with_quant` 38, `t64_norm_quant` 37, `e_step` 34, `t64_quantize_act` 22, `g3_trained_route` 26 ms/step. Float-to-int rounding (`lrintf`) alone is 94 ms/step.
- Ares RSP spin (350 ms/step) and PI poll/IRQ (294 ms/step) are waits and are not comparable to the console's 553 ms PI wait; Ares models neither SC64 PI timing nor SD.
- Caveats: the average covers 124 prefill steps (slow PI timing, short context) plus 4 decode tokens, so per-step attention and PI numbers differ from decode; the match with 438 ms is a consistency check, not a physical measurement. Confirm on the console with chain CPU counters (b-7bk.8.20).
