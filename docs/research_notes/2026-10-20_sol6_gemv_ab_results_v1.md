# SOL6 (manual GPT-6 Sol) vs SOL5 RSP INT4 GEMV: physical A/B results v1 (2026-10-20, PDT)

Owner: T64 Co-design Lead. Inputs: Sol brief `manual_sol_20261020/rsp_int4_gemv_brief_v1.md` (98797a8), Sol answer
`manual_sol_20261020/answer_sol6/` (d4e4f86, as received), receipt review 102cab2 (cursor log 13:4x, b8870eb), harness fix d9d3ee6.
Labels: MEASURED-PHYS = console CP0 ticks (46.875 MHz) under `sc64_session`; ANALYTIC = Sol or me, frozen before measurement.

## 1. Receipt review (source, before any console run)
- Our SOL5 `.S:7-8` comment claims a "startup absolute-sum guard". It exists only as `rb_scale_bound` in
  `resident_block_rsp_v2/rb_math.c:54-64`, which the e2e decoder / SOL5 build does not link, so the comment is false for this path.
- Sol's VADD-cancellation claim is a real SOL5 contract bug: the high-word VADD saturates, so a prefix that overflows and then
  cancels (9 negative / 7 positive groups) yields a wrong result. SOL6 fixes it with modular VADDC plus a captured carry. Real
  weights never hit the case (every real-weight run below is bit-exact on both kernels); the shape bench EDGE line tests it physically.
- DMA claim: the height-1 `DMA_SIZE(K*8,1)` scale-slab fetch is consistent with the source. Diff limited to the scale cursor /
  slab DMA + carry add, as Sol stated.

## 2. Decoder A/B (MEASURED-PHYS; 20 sessions, alternating, 14:0x-14:27 PDT)
Raw: `Tensor64-Private/working/sol6_gemv_eval/ab_runs/ab2_{wide_gate,full_decoder}_{1..5}_{sol5,sol6}/strict.json`;
summary `ab2_summary.json`; analyzer `scripts/analyze_sol6_decoder_ab.py` (b615faf). ROMs: decoder SOL5 bfd8db9f / SOL6 2b833e7b;
wide gate SOL5 c2d6ad0a / SOL6 4ccdca63. **20/20 sessions strict PASS, bit-exact to the host reference (5 prompts each).**

Full decoder, ms per token, mean [min, max] over 5 sessions (session spread is < 0.01%):

| stage | SOL5 | SOL6 | delta |
|---|---:|---:|---:|
| body GEMV (prefill avg, 25,559,040 MACs) | 211.578 | 213.755 | +2.177 (+1.03%) |
| head GEMV (8192x512 tied) | 34.439 | 34.593 | +0.154 (+0.45%) |
| act (SwiGLU + residuals; CPU) | 33.709 | 43.118 | **+9.409** |
| asoft (softmax; CPU) | 50.192 | 60.196 | **+10.004** |
| all other stages | 100.0 | 100.0 | -0.06 |
| total ms/token | 430.405 [430.386, 430.430] | 452.248 [452.225, 452.262] | +21.84 (+5.08%) |

Body throughput: SOL5 120.80, SOL6 119.57 MMAC/s. Head: SOL5 121.79, SOL6 121.25 MMAC/s.
Wide gate (kernel ticks inside the knowledge path, 3 reps x 3 cases x 5 sessions): kn_gemv SOL6 +0.41% to +0.67% slower.

**Confound found (STATIC, ELF analysis):** about 19.4 of the 21.8 ms/token sits in two CPU stages SOL6 does not touch. The SOL6
harness adds about 0x2c0 bytes of scale-repack code to `main()`, so every later function moves by +0x340, and `.data`/`.bss`/heap
move by +0x420/+0x438/+0x4e0. `scripts/audit_icache_hotset.py` on both ELFs: SOL6 has a new **call-edge I-cache conflict
`lrintf` <-> `t64_swiglu` (8 shared lines)**. `t64_swiglu` now starts at I-cache index 0x0 and spans 0xab8, covering `lrintf`
at 0x870-0x954, so each per-element `lrintf` call evicts the loop. In SOL5 that conflict hit the tiny `t64_kv_store` instead.
`attention` (asoft) has identical I-cache conflicts in both builds, so its +20% per element is attributed to D-cache placement
(the heap-allocated `g_state` moves +0x4e0 against the fixed stack `sc[]`): HYPOTHESIS until the control below runs.

## 3. Frozen predictions (written before the console runs in sections 4-5; commit sha = this note's first commit)
Layout control ROM `full_decoder_sol5_layoutpad_v1` (rom ab59da15...): the SOL5 kernel built with `--layout-pad
text=0x318,rodata=0xe0,data=0x18,bss=0xa8` (cd30e9c/a666402). Every hot e2e_core, kernel and libc function, rodata, `_gp`,
`.bss` and `__bss_end` (heap start) sits at SOL6's address; the only differences are RSP ucode images (-24 B, DMA-only), malloc
bins, and `rsp_key`/`rsp_val`/`main` (-0x80; akey/aval unchanged in the A/B).
- L1: bit-exact on all 5 prompts (expected.json identical to SOL5's).
- L2: act = 43.1 +/- 1.0 ms (SOL6 level, not SOL5's 33.7) -> the I-cache conflict is the cause.
- L3: asoft = 60.2 +/- 1.0 ms (SOL6 level, not SOL5's 50.2) -> the layout shift (D-cache) is the cause.
- L4: body GEMV in [211.3, 213.9] ms; (SOL6 - control) is the kernel-attributable GEMV delta.
- L5: total in [447.5, 452.5] ms/token.

Shape bench v5 (`build_sol6_shape_bench.py`, guest schema v2 adds the RSP-only window; ROMs sol5 d1977979..., sol6 972b246d...):
Sol's ranges are scored as pre-registered (SOL6 median MMAC/s per shape, same per-call method as the 120.7 decoder baseline, so
CPU unpack and cache maintenance are included). My own ANALYTIC expectation: SOL6/SOL5 per shape in [-1.5%, +0.5%] (not
faster, consistent with wide-gate kn_gemv); all four of Sol's ranges HIT, because each range also contains SOL5's level. EDGE:
SOL5 `got != expected` (saturation), SOL6 `got == expected`.

## 4. Shape bench results
PENDING (3 alternating pairs).

## 5. Layout control result
PENDING (1 session).
