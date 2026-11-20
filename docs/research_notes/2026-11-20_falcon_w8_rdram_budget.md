# Falcon W8 RDRAM allocation budget and slab2 feasibility

Measured 2026-11-20 on the Mac Pro from **main a8b2f7627** (merged pump3), a fresh worktree, the exact pinned W8 bank header/directory and the physical pump3 log. This is a memory-accounting and lifetime audit, not an assertion that an untested scheduler is faster.

## Ground truth and accounting conventions

- Hardware Expansion Pak RDRAM: **8,388,608 B (8 MiB)**. Physical pump3 `guest.log` reports `FALCON_SD_ASYNC_BUF,cap=488448,heap_used=7839016` after `sd_allocate`, then `SMOL_INIT,ctx=64,max_prompt=19,heap_used=7844216` after RSP initialization. These are **allocator-used counters**, not RDRAM bytes remaining for new contiguous allocations. Reported heap top `0x807ed000` and stack floor `0x807f0000` leave only 12,288 B of sbrk/stack separation. Linker ELF: text 281,076 B, data 20,216 B, BSS 68,644 B, `sd_log_buf` static BSS 32,768 B.
- Build: `falcon_w8_raw_full FALCON_W8_RSP=1 FALCON_W8_STAGE=1 FALCON_W8_ASYNC=1 FALCON_W8_LOOK=13312 FALCON_W8_LBA=4610560 FALCON_W8_RESIDENT_BYTES=52051968 MODEL_FALCON_STATE_LOAD=1 FALCON_W8_TAG=_slab2`, 58,671,104 B ROM. `FALCON_PIN_SLABS=0 SMOL_MAX_NEW=32 SMOL_MAX_CTX=64 SMOL_PROMPT_TRUNC=19`. Ares TestFS excludes this async transport.
- The frozen host-prefill state header actually contains **P=14, MAX_CTX=64** and 5,148,672 B of state payload. The loader copies directly into the persistent conv/SSM/KV buffers. There is **no retained second state copy**. The max of *all* prompt records is 19 and determines allocation P=19, although this `STATE_LOAD` build skips local prefill and uses P=1 during each decoded step.
- `SD_SLAB_BYTES=1696*16*36=976,896`; current single slab is partitioned into two 488,448 B slots. The pinned bank directory has 217 tensors; the largest **ordinary nonsplit matrix slab** is **442,368 B**. There are two important exceptions. Each `in_proj` slab is 976,896 B, and its group-split parts are 434,176 B / 434,176 B plus 108,544 B metadata. **Tied vocabulary head tensor 0 has a 589,824 B slab** (524,288 B codes + 65,536 B metadata), split for RSP head GEMV, **but legacy embedding reads its full 589,824 B slab**. The smaller-slot candidate must use two bounded 262,144 B code reads and a 65,536 B metadata read, then feed original `falcon_w8_embedding_group` math. Every oversized matrix remains group-split; any full-slab fallback would overflow a 442,368 B slot.

## RDRAM allocations >= roughly 16 KiB

Source: `benchmarks/n64/falcon_decoder.c` (`sd_load`, `sd_allocate`, plus compiled `sd_log_buf`); source-macro byte calculations are exact for the retained payloads, excluding allocator bookkeeping/alignment and libdragon allocations.

| Owner / buffer | Payload B | Lifetime and reuse constraint |
| --- | ---: | --- |
| `s->ssm` float32 Mamba states | 4,718,592 | **Persistent** across all 24 layers and all generated tokens; W8 selects F32 state, changing precision changes numerics. |
| `s->slab[0]`, two half-slots | 976,896 | **Decode streaming**; while RSP reads current slab, PI may fill next. `in_proj` 976,896 B is processed by split groups, while legacy embedding also uses this full allocation for a 589,824 B head slab. |
| `s->kv` FP16 K/V, 64 context slots | 786,432 | **Persistent token history** for all 24 layers, both K and V; allocated 64 slots despite prompt cap 19 + 32 generated steps. |
| `s->params` FP32 nonmatrix coefficients | 537,344 | **Persistent** during every layer; raw parameter staging is freed after decoding big-endian float bits. Cannot alias with compute scratch. |
| `raw` FP32 parameter import bytes | 537,344 | **Boot-only transient**, allocated by `sd_load` then `free(raw)` before `sd_allocate`; not reclaimable a second time. |
| `s->conv` Mamba causal history | 258,048 | **Persistent** all 24 layers and all steps; included in the prefill snapshot. |
| `s->dots` RSP GEMV dot buffer | 162,816 | **Per-matrix** reusable but must coexist with current input/output and uncached/RSP staging. |
| `s->proj` shared in_proj / gate / up scratch | 128,896 | **Per-layer, prefill P=19 reservation**; `gate` and `up` already alias this allocation, not three copies. During state-load-only incremental decode P=1. |
| `s->h` activations | 38,912 | **Per-layer, prefill P=19 reservation**; one decoded position active after state load. |
| `s->q` Q / projection output | 38,912 | **Per-layer, prefill P=19 reservation**; needed independently of `h`. |
| `sd_log_buf` linked BSS | 32,768 | **Static persistent** SRAM log mirror; not in the heap-used counter. |
| `s->act` uncached RSP activations | 29,184 | **Per-matrix, prefill P=19 reservation**; reduced when only P=1 decoded. |
| `s->kvs` int8 KV scaling array | 24,576 | **Unused by W8 FP16**: only non-W8 attention calls `sd_kvs`; W8 directly stores FP16 K/V. A removable allocation with no numeric impact. |

Smaller allocations (each below 16 KiB) still count: `kb` 9,728 B, `vb` 9,728 B, `rope_cos` 8,192 B, `rope_sin` 8,192 B, `logits` 4,096 B, `xn` 2,048 B, `gsum` 1,824 B and `ascale` 76 B. `hdr` 256 B and `dir` 6,944 B are boot transients and freed. `sd_card_bounce` 8,192 B is static BSS. The explicitly counted retained dynamic payloads total **7,744,492 B**, leaving 94,524 B between that sum and the observed 7,839,016 B allocator-used number (struct/runtime/bookkeeping/allocations not enumerated here). No claim that 94,524 B is free. The 27-slot SD ring (7,077,888 B) and 13,312-sector look window (6,815,744 B) are **SC64 cartridge SDRAM**, not RDRAM: reducing them cannot free this heap.

## Conservative reclamation candidate for slab2

Only for this fixed `STATE_LOAD` W8 console configuration, while preserving header `MAX_CTX=64`, CRC calculation and numerical formats:

| Change (no quantization/weight modification) | Bytes reclaimed |
| --- | ---: |
| Allocate per-step scratch for P=1 rather than max prefill P=19 (act, h, q, kb/vb, proj, gsum, ascale) | 243,720 |
| Allocate FP16 KV storage for **51** slots rather than 64; `max_prompt=19 + SMOL_MAX_NEW=32` establishes the worst-case decoded context in this fixed run (adjust KV stride; keep state header 64) | 159,744 |
| Do not allocate unused W8 int8 KV scale buffer `kvs` | 24,576 |
| Two existing active SD/PI slots sized for ordinary nonsplit W8 matrices **442,368** B each, rather than 488,448 B; keep mandatory split path for 976,896 B in_proj and bounded embedding reads for 589,824 B tied head | 92,160 |
| **Gross freed for three-slot pool** | **520,200** |
| Third 442,368 B physical stage slot | **-442,368** |
| **Net allocator payload savings relative to pump3** | **77,832** |

A *third* 442,368 B slot alone is insufficient: the SD stage also needs correct state ownership and a scheduler able to hold one ready future slab while PI fills the following one. This requires explicit guards for split slabs, bounded **head embedding** reads, safe buffer selection while RSP uses the current slab, and no overwrite of held data. If that cannot be implemented and validated with strict 32/32 CRC parity and lower **both** mean/median than pump3 9.020/9.021 s/token, **do not keep** the candidate. In particular, simply raising `SD_STAGE_LOOK_SECTORS` will not solve the RDRAM or PI ready/held constraint.

## Measured slab2 experiment and keep/revert decision

One physical N64 console run of the proposed triple-slot design (`FALCON_W8_TAG=_slab2`, experimental commit `3fbf04695`) completed through the designated runner, `t64-console-runner/DONE/20261120T1500Z-falcon-slab2.receipt.md`, with **32/32 identical token IDs and logits CRCs** against the explicit pf52b reference. It did **not** improve timing:

| Metric | Pump3 baseline | Slab2 experiment |
| --- | ---: | ---: |
| Mean seconds/token, 31 timed tokens | 9.020320 | 10.287906 |
| Median seconds/token | 9.020524 | 10.051833 |
| Maximum seconds/token | 9.079615 | 14.605488 |
| Exposed SD wait mean, seconds/token | 0.414392 | 1.013700 |
| PI idle, ms/token, accounting window n=20 | 3,032.144 | 4,749.786 |
| PI DMA busy, ms/token, window n=20 | 6,006.730 | 5,348.571 |
| h0 Mamba staged-but-held, ms/token | 1,082.155 | 1,089.084 |
| h0 RSP late polling, ms/token | 0.122 | 508.086 |
| h0 SD-wait stage, ms/token | 424.693 | 812.694 |

The ROM logged `FALCON_SLAB2_STATS,lookahead_starts=3480,lookahead_hits=3480`: deeper requests were staged and consumed, but the Mamba-held time did **not** decrease and additional late polling and SD waits more than offset the overlap. Slab2 was **1.267586 seconds/token (14.053%) slower on mean** and **1.031309 seconds/token (11.433%) slower on median**, so **the change was rejected and its source reverted in a new commit `8180aeefd`**. The resulting decoder source matches main's merged pump3 source `a8b2f7627`.

The experiment's heap counter reported 7,761,192 B after `sd_allocate`, versus pump3's 7,839,016 B: **77,824 B less**, close to the 77,832 B modeled net savings. Of the **520,200 B gross payload reclaimed**, **159,744 B came solely from shrinking the KV stride 64→51**; the other 360,456 B came from eliminating prefill-only scratch (243,720 B), W8-unused KV scaling (24,576 B), and smaller stage slots (92,160 B). The third 442,368 B slot consumes the remaining gross reclamation. Crucially, this **51-position KV bound is benchmark-only**, relying on the specific P≤19 and 32-token generation cap. It is not generally safe as the default. **No KV shrink or three-slot scheduler was retained**: the default remains the original 64-position stride and pump3 staging. The runtime allocator after RSP initialization reported 7,897,480 B used, versus pump3's 7,844,216 B, underscoring that allocation payload savings do not guarantee better actual post-init heap behavior.

Reproducibility: candidate ROM `benchmarks/n64/falcon_w8_full_sd_rsp_slab2.z64` was 58,671,104 B; raw console log `t64-console-runner/runs/20261120T1500Z-falcon-slab2-1/guest.log`; PI table `/Volumes/NVM/AI_Agent_Runtime/workspaces/lead/lanes/t64-falcon-console/analysis/pi_table.py` on the log at window n=20; reference `/Volumes/NVM/Tensor64-Private/results/falcon-w8/physical-20261119T042619Z-pf52b/falcon_w8_full_sd_rsp_state_pf52-guest.log`. The original W8 tied-head embedding codes and metadata were independently compared byte-for-byte for all 32 reference token IDs under its bounded three-read reconstruction. Ares TestFS excludes the async SD/PI transport path, so it was not used as physical pacing evidence. **SHA deferred; no hashing/re-hashing.**
