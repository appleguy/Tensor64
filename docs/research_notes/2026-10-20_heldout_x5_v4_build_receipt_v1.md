# Held-out X5 v4 build receipt: G2 combo schedule (P5 ring + 8 SD reads/token), Engram stand-in, event trace (2026-10-20)

Task: `docs/research_notes/2026-10-20_task_heldout_x5_v4_combo_sd_trace_v1.md` (from t64-codesign). Build and host tests only: no console, cart, USB,
serial or SD access, no `scripts/run_*` or `scripts/sc64_*` executed, `codesign/tools/capacity_candidates_v1.py` untouched.
Evidence class of everything below: BUILD + HOST. No physical number is claimed.

## Commits
- `b526ab8` sources, builder, runner, verifier, tests
- `be8e6cf`-successor fix commit "fix sector dump hex buffer size" (the first build failed `-Werror=array-bounds`: 512 hex chars into a 257-char buffer; rebuilt from the fixed commit; failed output kept at `build_r1/f1024.failed_hexbuf`)
- this receipt (see `git log -- docs/research_notes/2026-10-20_heldout_x5_v4_build_receipt_v1.md`)

ROM build source ref for the shared decoder: `8e73370` (same pin as X5 v3 / W7), plus the W7 schedule hooks and a stage-hook patch to the `TICK` macro.

## ROMs (zhash sha256) and builds
| ROM | build dir | sha256 | bytes | build id |
|---|---|---|---|---|
| F1024 | `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/build_r1/f1024/x5v4_f1024.z64` | `68822549b02d389af978140a4966215faaf729ea365f1142b1137a87828669b1` | 9,404,416 | `t64rom1:x5v4f102483af501762f3a02eaf` |
| F1344 | `.../build_r1/f1344/x5v4_f1344.z64` | `ce0bf792ef215921b1e14a802ff3d2a4ab9d7744b5652fbbefafb95c97f9eb34` | 10,895,360 | `t64rom1:x5v4f134437f3387ed427e17600` |

ELF sha256: F1024 `3dc92e2a8ffac318fa40b4ebcb6305791f5f9d8b91a6d96a559dd72afa2064fb`, F1344 `17759e00a72e194225a37c03551dec8b3d55608912e987cca88591fd23378dbc`.
Each build dir has `manifest.json` (all source/asset hashes, toolchain hashes, expected, plan, geometry), `expected.json`, `engram_proj.bin`,
`icache_alias_check.txt`, `icache_hotset_audit.txt`. Staged `sc64aux`/telemetry/crash files were checked byte-equal to the live versions
(`staged_equal_live:*` hashes in the manifest); `sc64aux.c` last revision is an ancestor-check pass of `f9f8d2a`.

Host oracle (one per width, `-DE_F_CFG`): F1024 token 1441 crc `5cd33d22` (identical to W7's `x5g3` oracle, so the width plumbing did not change F1024);
F1344 token 3734 crc `474aa5a4`. All cases of a width share the oracle value: the Engram stand-in never feeds the model.

## Cases
- F1024: `ring_cr` (polled ring control), `p5`, `p5_notrace`, `p5_sd8_tokstart`, `p5_sd8_deferred`, `p5_sd8_async` (stub, last)
- F1344: `p5`, `p5_sd8_tokstart`, `p5_sd8_deferred`, `p5_sd8_async` (stub, last)
- Protocol as v3: 127 prefill steps + 1 timed decoded token (ctx 128), 768 loads, 3-slot ring. SD cases run the SD policy and the Engram stand-in
  on every prefill step and on the decoded token (8 reads per token, real token ids). Only the decoded token is timed/traced.

## Layer bytes and slot layout
| | layer bytes (all 6 layers equal) | slot_bytes (align64) | 3-slot ring | CPU-read offset in a record |
|---|---|---|---|---|
| F1024 | 1,131,008 | 1,131,008 | 3,393,024 | 1,122,816 |
| F1344 | 1,378,688 | 1,378,688 | 4,136,064 | 1,370,496 |
Rule unchanged: load k -> slot k%3; a slot may be overwritten once load k-3 finished its last pass (loop 1). PI bytes per token: 6 layers x layer bytes.
Record = 7 matrices (codes+scales, 64 B aligned), then attn/ffn norms and two step embeds; only the tail after the CPU-read offset is invalidated after a fence.

## RDRAM
Builder estimate (conservative, assets + engram projection 132,096 + trace buffers 73,728 + static SD/Engram buffers + 512,000 allowance):
F1024 6,276,928 B (limit 7,597,480), F1344 7,019,968 B (stretch limit 8,357,228). The ROM measures the real high-water per case (`rdram_highwater_bytes`
in `X5_CASE_IO`) and **fails the case** above the per-width limit (compiled in as `X5V4_RDRAM_LIMIT`); the verifier fails above it too. The physical high-water is not known until a run.

## I-cache
`scripts/check_icache_alias.py --pair attention:lrintf` passed for both ELFs (`any_overlap: false`; attention at 0x8001a000, size 2368 via the W7 4096-aligned patch).
`scripts/audit_icache_hotset.py` (full output in each build dir): hot_bytes 22,888, hot_functions 33, lines_with_conflict 253 for both ELFs (identical, same hot set); the same
"missing_roots" entries as the MoE-era audit (t64_rmsnorm, moe/route roots) appear and are irrelevant to this decoder.

## Tests (host)
- `python3 -m pytest experiments/t64_quality/test_heldout_x5_v4.py` -> 12 passed (0.8 s):
  - `test_x5v4_sched.c`: v3 chain regressions (last-load completion is not a stall, PI reset is not completion) plus 40 random-interleaving runs of 128 steps x 12 passes with the SD-pending flag
    (`sd_hold`): ISR/poll randomly interleaved, an ISR call placed inside a single `if` between the pending read and the stall verdict, the deferred job run at a poll point with the PI idle,
    forced at pass 1; asserts no DMA starts while `sd_hold` or an SD job is active, one DMA in flight, all 768 loads complete, `sd_hold` never reads as a stall.
  - `test_x5v4_engram.c`: `x5e_calc_lba` equals the repository `sc64_sd_engram_calc_lba` (compiled from `benchmarks/n64/sc64_sd_engram.c`, same bank config) on 200,000 random pairs; FP16 flush rules; row decode; CRC32 check value.
  - Python hash/lookup port equals the C header; the Python Engram oracle (dequantize -> `t64_quantize_act` -> `t64_gemv_i4_q6` -> CRC) equals a C program linking the real kernels (`host_engram_oracle.c`).
  - Verifier: legal synthetic 12-pass trace passes; each invariant has a mutation that is caught (two DMAs, SD read during DMA, slot overwritten early, pass before READY, Engram late/missing, rows not read); USB trace round trip + CRC; capture contract; runner treats only `ERROR,X5V4_ASYNC_STUB` as expected.
- No ROM was run (no emulator, no console), so on-console behaviour of every new code path is untested. The first physical run is the first test of the ROM-side trace, SD and Engram code.

## SD policies as built (decoded token; prefill steps run the same policy untimed)
LBAs: `x5e_lookup(ids, token_index, j)`, j = order*4+head: order 2 keys on prev, order 3 folds prev2 into prev, head k perturbs the key (constants in `x5v4_engram.h`), then the repository
MurmurHash2 `calc_lba` over bank LBA 8192..524288 (the span ROM A / `sd_tail_probe` verified), 128 B entries (4/sector). This is a stand-in key derivation with the real hash, not the trained model's Engram v2 hash.
Reads: `cart_card_rd_dram(buf, lba, 1)` x8 into 8 x 512 B RDRAM buffers; each read timed alone (two Count reads); sector CRCs/stand-in checks run after the window. The repository `sc64_sd_engram` MMIO driver is not used (broken on hardware, see async).
1. `p5_sd8_tokstart`: at t0, `chain_quiesce()` (sets `stopped`, polls until the in-flight DMA is observed complete; timed as `sd_pi_wait_ticks`, trace SD_PI_WAIT), 8 reads (SD_JOB 0), `chain_resume()` kicks the chain. Counted inside the timed token; `compute_ticks` excludes it.
2. `p5_sd8_deferred`: at t0 `sd_pending=1` and `chain.sd_hold=1` (new volatile word checked by `w7_chain_may_issue`, so the ISR and polls stop issuing; the in-flight DMA completes normally). `sd_service(false)` runs at every poll/fence point (pass-0 wait loop, after the 8 reads release `sd_hold` and kick the chain); only when `chain.pending==0`. Deadline = start of layer-pass 1: if still pending, `SD_DEADLINE_HIT` is traced, `deadline_hits++`, and `sd_service(true)` waits for the DMA exactly like tokstart (SD_JOB 2). Token end forces any leftover job.
3. `p5_sd8_async`: **documented stub that fails loudly** (see below).
Engram stand-in after layer-pass 0 (before pass 1 begins, rows must be present or the case errors): CPU dequantizes 8 rows (32 B packed INT4 offset-binary nibbles + BE FP16 scale at +32 inside the 128 B entry; subnormal/Inf/NaN scale -> 0) into a 512 float vector, `t64_quantize_act`, one 512x512 INT4 GEMV through the same cached_wait overlay into `raw`, unpacked into a scratch (`eng_dots`). The 512x512 matrix is a 132,096 B DFS asset (`engram_proj.bin`, random INT4, seed+7) held resident in RDRAM.
Sector contents on the card are unknown to the host, so the oracle is built from the hardware's own reads: after the window the ROM (a) CRCs the 8 sectors, (b) recomputes dequantize+quantize+GEMV on the CPU and compares with the RSP scratch (`cpu_ref_match`), (c) re-reads the 8 sectors and compares (`reread_match`), and (d) dumps the 8 sectors over USB (`X5SEC` lines, hex). The verifier recomputes the scratch CRC in Python from those dumped bytes (`engram_oracle`), checks the dumped bytes against the SRAM sector CRCs, and recomputes the logged LBAs from the prompt ids with its own port of the hash.

## SD async: not buildable as a real measurement
Evidence: `docs/research_notes/2026-10-19_sd_tail_probe_physical_results_v1.md` finding 5 (MEASURED-PHYS): `sc64_sd_engram_prefetch`, `wait_ready` and `dma_to_rdram` returned 0 but the staging bytes at 0x13F00000 stayed stale; consistent with the SC64 ROM write-protect (`cart_card_rd_cart` -> FPGA error 0x4000, `2026-10-14_engram_on_device_v1.md`).
Nothing in the repository shows an SD-to-SDRAM read overlapping a PI DMA from SDRAM, and no SC64 firmware source was available here to settle whether the command is blocking. The stub therefore touches no PI/SD/SC64 register: it logs `T64BENCH,X5V4_ASYNC_STUB` and `ERROR,X5V4_ASYNC_STUB,...`, runs last, and the ROM ends with `STATUS,heldout_x5_v4,passed_with_async_stub_failure`. The runner and verifier accept exactly that ERROR line for stub cases. To measure async, the SDRAM write-protect problem has to be fixed first (separate task).

## Trace schema
8-byte records `{u32 CP0 Count (BE), u8 type, u8 src (0 main / 1 PI ISR), u16 arg (BE)}`; main and ISR events use separate single-writer buffers (8192 and 1024 events) because the ISR can interrupt a main-thread record; merge by tick.
Types (`x5v4_trace.h`): 1 PI_ISSUE(k) 2 PI_COMPLETE(k; src=1 seen by ISR else poll/fence, so poll-observed ends are an upper bound) 3/4 ISR_ENTER/EXIT 5/6 SD_READ_BEG/END(sector) 7/8 SD_ASYNC_ISSUE/READY (reserved, unused) 9 RSP_SUBMIT(kind<<12|n; kind 0 gemv 1 key 2 val 3 engram) 10/11 RSP_WAIT_BEG/END 12/13 STAGE_BEG/END(SOL5 stage id) 14/15 FENCE_BEG/END(k) 16/17 CACHE_BEG/END(1 wb 2 inv 3 wbi 4 fence-inv) 18 SLOT(state<<12|slot<<10|k; 1 LOADING 2 LOADED 3 READY) 19/20 PASS_BEG/END(pass 0..11; BEG after prepare/fence/map, END at the next prepare or token end) 21/22 SD_PI_WAIT_BEG/END 23/24 ENGRAM_BEG/END 25/26 SD_JOB_BEG/END(0 tokstart 1 deferred 2 forced) 27 SD_DEADLINE_HIT 28/29 TOKEN_BEG/END.
Transport: no printing in the window. After the chain is quiesced the ROM prints `X5TR,case=,buf=m|i,i=,n=,hex=` lines over USB `debugf` (16 events/line) and writes `T64BENCH,X5_TRACE,...,main_events,isr_events,dropped,crc_main,crc_isr,t0,t1` to the SRAM telemetry. The SRAM text budget (31.9 KB) cannot hold 2,000+ events x 6 cases, so the events travel on USB and the verifier binds them to SRAM by count and CRC32 (zlib CRC of the concatenated 8-byte records). `guest_usb.log` is saved by the runner. If the USB log is incomplete the capture fails (no silent partial trace).
Verifier outputs (`<capture>/trace/<case>.json` Chrome Trace Event Format, ph X/i, pid 1, tid 1 CPU, 2 ISR, 3 RSP, 4 PI, 5 SD, opens in Perfetto UI; `<case>.csv`) and `strict.json` with per-engine busy/idle (+ PI gap count/max/sum), invariants (<=1 PI DMA in flight; no SD read during a DMA or DMA issue; no slot overwrite before the previous owner's last pass ended; no pass before its slot READY and READY not before LOADED; Engram job end < stand-in start, pass 0 end <= stand-in <= pass 1 begin; exactly one SD job and one stand-in per decoded token; zero dropped events), per-case ms/token, `delta_ms_vs_ring_cr` (F1344: vs `p5`), SD read p50/job/wait/deadline hits, and `trace_overhead_ms` = `p5` - `p5_notrace` against the 0.5 ms target. The `p5_notrace` case has `e_stage_hook` NULL and `x5t_on` 0; the `if (hook)` / `if (x5t_on)` tests remain in every case, so the measured overhead is the event recording, not those tests.
Tracing cost to expect: ~1,500-2,500 events, one Count read + 8-byte cached store each; cached stores add some D-cache traffic. Not measured yet.

## Known limits / things I could not do
- Nothing ran on hardware or an emulator; ROM-side code compiled with `-Werror` array-bounds on, linked, passed the alias check and strict host tests only.
- `sd_bringup()` runs lazily at the first SD case with PI DOM1 temporarily at the libdragon boot values 0x40/0x12/7/3 (an assumption mirroring ROM A, which used the unmodified boot timing for `cart_card_init`), then restores 5/5/15/1 and verifies the readback. The non-SD cases never touch `cart_card_init`, so they keep the accepted v3 PI state.
- Unverified on hardware: that libcart `cart_card_rd_dram` coexists with the registered PI interrupt handler (the ISR will count `isr_stale` for libcart's own DMA completions, harmless by design); that `data_cache_hit_invalidate` of the 8 sector buffers is sufficient coherence (ROM A relied on libcart); the SRAM payload fit (estimate ~2.3 KB/case from W7 B s7 captures + ~0.6 KB per SD case, well under 31.9 KB, not measured).
- The decoded token is the last of 128 so no next-token loads are queued (same as v3/W7): its start state is warm ring prefetch from the previous token, its end has no prefetch tail; steady-state per-token cost with a next token queued may differ.
- `tokstart` time includes up to one full DMA (~76-92 ms) of waiting; that is the policy's cost, not a bug.
- SRAM `X5_LAYER_BOUNDARY` lines are kept from v3 for every case (12 lines/case).
- Session estimate (builder): F1024 620 s, F1344 420 s (<900 s, one ROM per session; no split needed). Worst case if an SD case runs slowly is still below the runner's 780 s capture budget; if a session is cut, split by running the F1024 ROM first.

## Exact HIL commands (operator: SC64 lock, after freezing predictions)
```
cd "/Volumes/NVM/AI Coding Projects/Tensor64"
python3 scripts/run_heldout_x5_v4_physical.py \
  --build /Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/build_r1/f1024 \
  --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/captures/<session>_f1024
python3 scripts/run_heldout_x5_v4_physical.py \
  --build /Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/build_r1/f1344 \
  --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/captures/<session>_f1344
# offline re-verification / trace extraction (host only), per capture:
python3 experiments/t64_quality/verify_heldout_x5_v4.py --capture <capture dir> --build <matching build_r1 dir>
```
The runner validates the build manifest and ROM/ELF hashes, uploads with `--no-shadow`, saves `guest_usb.log` and the CRC-checked SRAM image, and writes `strict.json` plus `trace/*.json|csv`.
