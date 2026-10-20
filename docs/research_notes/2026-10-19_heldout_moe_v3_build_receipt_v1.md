# Held-out MoE v3 build receipt (2026-10-19 PDT, Sonnet medium)

Host build + host tests only; no console, cart, USB, serial or SD touched (`scripts/run_*`, `scripts/sc64_*` not run).
Task: `2026-10-19_sonnet_task_heldout_moe_v3_rom_v1.md`. v1/v2.x files unchanged; `codesign/tools/capacity_candidates_v1.py` untouched (no capacity-plan JSON is part of this task, so none was written or verified).

## Commits
- Sources `94e63bb` (pushed to main): `benchmarks/n64/heldout_moe_v3/{main.c,moe_contract.[ch],host_reference.c,slot_test.c}`, `scripts/build_heldout_moe_v3.py`, `scripts/run_heldout_moe_v3_physical.py`, `experiments/t64_quality/verify_heldout_moe_v3.py`, `experiments/t64_quality/test_heldout_moe_v3.py`. Built from the committed tree after the commit.
- Receipt: this file (separate commit).

## Build
`python3 scripts/build_heldout_moe_v3.py --reps 1 --prompts 2 --gen 6 --output /Volumes/NVM/Tensor64-Private/working/heldout_moe_v3/build_v3_r1p2g6`
- ROM sha256 `b160b3c679ff18fdacb577f71486d0456086573ad387c0074fe1b2ac6d9279b1`, 34,078,720 B (cart limit 0x3fe0000), build id in `manifest.json` (`t64rom1:heldM3...`), 48 expert banks, 48 oracle rows.
- Staged copies verified in the build dir: `hardware_telemetry.[ch]`, `sc64aux.[ch]`, `crash_recovery.[ch]` byte-equal to the live repo files; staged `main.c` and builder hash-equal to the committed files; GEMV overlay = `rsp_gemv_pipeline_cached_wait.S` (manifest `gemv_overlay_sha256`); link order `main.o e2e_core.o moe_contract.o ...` (as v2.3).

## Protocol deviation (needs your eye)
Context is 128 tokens, so prompt + generated must satisfy `(prompt-1) + gen <= 128`. With 6 generated tokens the prompt length is **123** (v2.3: 126 with 3). The builder derives it as `129 - gen`; manifest `prompt_tokens=123`, `generated_tokens=6`. Everything else in the protocol is as asked (2 prompts x 6 tokens, 1 rep).

## Cases, bank bytes, slot layout
| case | shared FFN | experts | f_e | bank bytes (exact) | slots/layer | cache ops |
|---|---|---|---|---|---|---|
| `ctrl_resident` | 1024 dense | - | - | 0 | 0 | - |
| `t2_moe8` | 512 | top-2 of 8 | 256 | **208,896** | 2 | v2.3: pre-DMA `writeback_invalidate` + post-fence `invalidate`, per fetch, over each slot |
| `t2_moe8_cr` | 512 | top-2 of 8 | 256 | 208,896 | 2 | none per fetch; one `writeback_invalidate` of all slots at case start (outside timing) |
| `x3w_moe8` | 256 | top-1 of 8 | 768 | **626,688** (1.5x v2.3's 417,792) | 1 | v2.3 |
- Bank = gate (f_e x 512) + up (f_e x 512) + down (512 x f_e), each matrix `rows*cols/2` code bytes + `rows*cols/32` scale bytes (one RSP tile-scale copy + 7 padding copies, same rule as v2.3). Matrix offsets are 64-aligned for both families.
- Slots: `memalign(64, bank_bytes)`, `slots[layer][k]`; expert k of the router's top-k goes to `slots[layer][k]`. Totals: t2 = 6 x 208,896 = 1,253,376 B (same as v2.3's 3 x 417,792); x3w = 3 x 626,688 = 1,880,064 B (+626,688 B).
- Routing: previous-token hidden, same scoring as v2.3 for all 8 experts; top-2 by score, ties to the lower index (best first, then second); picks always distinct. Output `x += shared_down + down_e1 + down_e2` (unweighted, left-to-right float adds). Each expert re-quantizes the normed input (the quant buffer is overwritten by the previous down GEMV).
- Prefetch for token t+1 is issued after layer l's last loop (r=3) for l=0,1,2: both experts of the layer back to back, **one DMA in flight, issuing the next fences the pending one**. Consequence (inherent in the literal rule): in `t2_*` the first expert's DMA is fenced the moment the second is issued, so its transfer is not overlapped with compute; only the second expert's DMA overlaps the next layer's pass. The fence-wait instrumentation shows this directly. x3w's single 626,688 B DMA per layer overlaps one pass and is expected to expose wait.
- Top-k context fields, `loaded[l][k]`/`loaded_expert[l][k]`, loop-0 fence-then-check-all-slots, `max_inflight` counter (guest prints `max_dma_in_flight`, host oracle fails if it exceeds 1).

## CPU-read audit of expert slot memory (basis for the cheap-cache case)
Every consumer of slot memory: `expert_mat()` builds `e_mat` pointers only; they go to `be->gemv` = `rsp_gemv`, which only converts `m->codes`/`m->scales` to physical addresses for the RSP (`phys24(m->codes)`, `phys24(m->scales)`, `main.c`). No CPU load from slot memory exists: `e_code`/`e_scale_q15` are used only for the resident embedding (`e_step` embed), `t64_gemv_i4_q6` is only reached through `cpu_gemv` (host oracle backend, not the ROM), the epilogue/quantizer read `q6`/`act`/`sums` (separate RDRAM buffers), and `moe_contract.c` never indexes `codes[]`/`scales[]`. libdragon `dma_read_async` does no cache op itself (source `src/dma.c`, only `UncachedAddr`). Result: **no post-fence op is needed** in `t2_moe8_cr`; the one allocation-time `data_cache_hit_writeback_invalidate` over all slots removes any dirty/stale line from the heap's previous tenant. A source test asserts the contract has no `e_code(`/`t64_gemv_i4_q6`/`->codes[`/`->scales[` use. (Static audit, not a hardware proof: bit-exact oracle on the console is the check; a mismatch there would mean a stale-line hazard.)

## Instrumentation
- Per decoded token (RAM buffer, printed after each case/prompt's timed windows as `T64BENCH,HM_TOKEN,rep,prompt,case,gen,src,issues,fence,pi_fence,pre,post,router,fetches`): fence-only wait ticks, PI issue-to-fence ticks (DMA start to fence return), pre-DMA cache-op ticks, post-fence cache-op ticks, router ticks, fetches, source flag (`src` 1 = `prepare_first_token`, 0 = prefetch from the previous step).
- `main.c` never calls `prepare_first_token` (v2.3 flow), so every decoded token is `src=0`; "prefetched tokens only" equals all tokens, so the verifier also reports means over prefetch-issuing tokens (`gen < last`, which run the layer-end prefetch). The three mean blocks (`per_token_means_all_decoded_tokens`, `_prefetched_tokens_only`, `_prefetch_issuing_tokens`) are in `strict.json`.
- Existing summary fields and SOL5 stage accounting kept (v2.3 meaning of `pi_wait_ticks`/`pi_ticks`: they include the post-fence cache op); new summary fields `top_k, slot_bytes, max_dma_in_flight, fence_ticks, pi_fence_ticks, pre_cache_ticks, post_cache_ticks`; SD summary fields kept at zero. `HM_ORACLE` now carries both routes per layer (6 route fields) + reuse.
- Boot SD init + read-only geometry check kept; no SD reads in the decode cases. New named failures: `ERROR,rdram_size|dfs_init|prompts_asset|prompts_header|state_alloc|router_asset|bank_asset|pi_dom1_readback|slot_alloc|ids_alloc|prompt_length|run_case,...`.
- Shared FFN keeps v2.3's dead `i=512..E_F` zero-fill of gate/up (timing parity).

## Guards
- I-cache alias `attention:lrintf`: `any_overlap=false` (attention 0x80012ba0 size 2220, lrintf 0x80000870 size 228); `icache_alias.json` in the build dir.
- `scripts/audit_icache_hotset.py` (output `icache_hotset.txt`, 41 hot functions, 24,340 B, 49 conflicts, 5 call-edge conflicts): `rsp_gemv`/`rspq_next_buffer` 15 lines, `t64_moe_ffn_override`/`t64_quantize_act` 10, `lrintf`/`t64_swiglu` 8, `rsp_key`/`rspq_wait` 4, `data_cache_hit_invalidate`/`rsp_key` 3. Static whole-function analysis (2 requested roots absent: inlined); informational.
- RDRAM high-water per case (ESTIMATE from v2.3 captures, not measured; limit 7,597,480): ctrl 6,416,256; `t2_*` ~6,480,792 (same slot bytes and weights512 as v2.3 x3_moe8); `x3w` ~6,513,048 (weights256 blob is 594,432 B smaller than weights512, slots +626,688 B). All leave > 1.08 MB headroom; the guest reports the real numbers and the verifier enforces the limit.
- Session time estimate (< 900 s required): v2.3 session 328 s for 8 case-prompts. v3 per case-prompt: ctrl (122+6) x 0.432 = 55 s; `t2_moe8` ~36 s; `t2_moe8_cr` ~35 s; `x3w` ~26 s (dense-256 prefill is cheaper); sum 152 s x 2 prompts + ~25 s load/boot = **~330 s** (plausible range 300-400 s).

## Tests
`T64_HELDOUT_MOE_V3_BUILD=<build> python3 -m unittest experiments.t64_quality.test_heldout_moe_v3 scripts.test_check_icache_alias` -> **22 tests OK** (0 skipped); without the env var 8 build-dependent tests skip. Coverage: bank layout/size both families, router blob, expected header (reps/prompts/gen/prompt length), context budget, **top-2 routing/slot test** (compiled C `slot_test.c` against the staged core: tie-breaking, distinct picks, slot assignment `slots[l][k]`, one DMA in flight, 6 fetches/token of 208,896 B, loop gating, reuse count; also run by the builder: `slot_test.log` `slot_test OK`), source contracts (no output in the timed window, cheap case has no per-fetch cache ops, CPU-read audit, boot SD + crash recovery first line, link order/alias/overlay), build validation, staged telemetry/crash-recovery equal live files, and a **synthetic full-SRAM capture** accepted by the strict verifier plus rejections (wrong fetch count, two DMAs in flight, cheap case with per-fetch cache ticks, decoded-id drift, router-pick drift).
Strict verifier (`verify_heldout_moe_v3.py`): bit-exact id/vector CRC/logit CRC and routes+reuse against the host oracle for all 4 x 2 x 6 tokens, fetch counts = plan (per token and per case), `max_dma_in_flight == 1`, per-token rows sum to the summary, cheap case has zero cache ticks, RDRAM limit, SD geometry, interleaved order.

## HIL command (not run; I run the console under the SC64 lock)
```
python3 scripts/run_heldout_moe_v3_physical.py --build '/Volumes/NVM/Tensor64-Private/working/heldout_moe_v3/build_v3_r1p2g6' --output '/Volumes/NVM/Tensor64-Private/working/heldout_moe_v3/captures/<session>'
```
(e.g. `<session>` = `20261019_v3_r1p2g6_s1`; the output directory must not exist.)

## Limitations
No physical evidence from this ROM: timing, high-water and bit-exactness on the console are unmeasured. The CPU-read audit is static. The two `t2` cases share one oracle (arithmetically identical); a console mismatch in `t2_moe8_cr` alone would indicate a cache hazard from dropping the per-fetch ops.
