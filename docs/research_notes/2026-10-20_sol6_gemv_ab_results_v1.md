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

## 4. Shape bench results (MEASURED-PHYS; 10 sessions, 5 alternating SOL5/SOL6 pairs, 14:50-15:02 PDT)
ROMs v7 (guest schema v3 = v2 + a 3 s hold before the first shape, 5c9be18; kernels, data and timing windows unchanged from the
v5 ROMs named in section 3): sol5 ee56669a..., sol6 26c3fd9c.... Raw: `Tensor64-Private/working/sol6_gemv_eval/shape_bench/
runs_v7/{1..5}_{sol5,sol6}/` (usb_log.txt, run_meta.json), `summary_v7.txt`; summarizer `scripts/summarize_sol6_shape_bench.py`.
Every session: `sc64_session`, terminal DONE pass=1, AUX reboot on exit, all six shapes `mismatch_rows=0` against the guest's
scalar C reference with guard canaries intact, and **one CRC32 per shape across all 10 sessions and both kernels**. (v6 pair 1,
14:43/14:44, also passed but USB lost 512x512 + 128x512 because the guest printed before the deployer debug listener attached;
kept as evidence in `runs_v6/`, not scored.)

Scored as pre-registered: SOL6 median MMAC/s per call, CPU unpack and cache maintenance included (section 3 method). Session
spread is <= 0.02% for every shape.

| shape | SOL5 median | SOL6 median | SOL6 vs SOL5 | Sol point / range (README:92-97) | Sol range | my expectation [-1.5%, +0.5%] |
|---|---:|---:|---:|---|---|---|
| 512x512 | 116.069 | 115.592 | -0.41% | 122.5 / 114..135 | **HIT** | HIT |
| 128x512 | 116.456 | 114.597 | -1.60% | - | - | MISS (-1.60%) |
| 1024x512 | 119.250 | 118.262 | -0.83% | 123.0 / 114..135 | **HIT** | HIT |
| 512x1024 | 120.026 | 119.184 | -0.70% | 122.0 / 112..134 | **HIT** | HIT |
| 8192x128 | 80.294 | 79.803 | -0.61% | 121.5 / 113..134 | **MISS** | HIT |
| 8192x512 | 116.439 | 115.955 | -0.42% | - | - | HIT |

RSP-only window (rspq_write..rspq_wait; no CPU unpack or cache ops), median MMAC/s, SOL5 -> SOL6: 512x512 131.72 -> 130.88
(-0.64%); 128x512 128.08 -> 127.58 (-0.39%); 1024x512 132.47 -> 131.13 (-1.01%); 512x1024 125.65 -> 124.74 (-0.73%);
8192x128 121.17 -> 120.11 (-0.87%); 8192x512 132.68 -> 132.06 (-0.47%).

EDGE (Sol's VADD-cancellation case, one 32-row prefix-overflow-then-cancel block per session): **SOL5 wrong in 5/5 sessions**
(expected -771634185, got -503526409, 32 rows wrong); **SOL6 right in 5/5** (got == expected, 0 rows wrong). My expectation HIT.

Reading:
- **Sol's ranges: 3 HIT, 1 MISS** (8192x128). The three hits are hits only because the ranges were wide (Sol: "A *zero*
  speedup is inside the ranges"): those point predictions are 2.4-6.0% high, and **the direction is wrong**: Sol predicted
  ~+1.5% (122.5/120.7), while SOL6 is slower than SOL5 on all six shapes, by 0.4-1.6% per call and 0.4-1.0% inside the RSP-only window.
- The 8192x128 miss is a modelling gap that SOL5 shares: at K=128 (2 scale groups per row) about one third of each call is CPU-side
  work outside the RSP window (SOL6 615,849 ticks per call vs 409,219 RSP-only), so the per-call rate is ~80 MMAC/s even though
  the RSP itself runs at ~120. Sol assumed body-like throughput. I missed it too: my "all four HIT" expectation assumed SOL5
  sits inside each range, and SOL5 runs at 80.3 here.
- Agrees with the decoder A/B at matched layout (section 5): body GEMV +0.90% slower, head +0.42%.

## Verdict
SOL6 is **correct**: every session was bit-exact (decoder A/B 10 SOL6 + 10 SOL5 sessions vs the host reference, 5 prompts each;
v7 shape bench 5 + 5 sessions vs the guest reference; the SOL5 layout control too). It also **fixes a
real SOL5 contract bug** (high-word VADD saturation when a group prefix overflows and then cancels), which Sol found by reading the
source and the console now confirms. It is **not faster**: 0.4-1.6% slower per GEMV, +2.14 ms/token (+0.48%) in the decoder
at matched layout. Sol's own README rule ("If gain is <1% within noise, abandon the layout change", SOL6_README.md:149) says
do not adopt SOL6 for speed. Keep
SOL5 and close the contract gap at zero runtime cost (section 6: a load-time `rb_scale_bound` check, or SOL6's carry if a
future weight set can reach the case). The decoder A/B's apparent 5% regression was mostly a layout artifact (section 5).

## 5. Layout control result (MEASURED-PHYS; 1 session, 14:45-14:49 PDT)
Raw: `Tensor64-Private/working/sol6_gemv_eval/ab_runs/ab3_layout_control_1/strict.json` (rom ab59da15..., status
accepted_bit_exact; ran in slot2 between shape pair 1 and the v7 pairs). One session is enough here because the 10 A/B decoder
sessions above vary by < 0.01%.

| stage (ms/token, decode) | SOL5 (own layout) | SOL5 at SOL6 layout (control) | SOL6 | frozen prediction | result |
|---|---:|---:|---:|---|---|
| bit-exact, 5 prompts | yes | **yes** | yes | L1 bit-exact | **HIT** |
| act (SwiGLU + residuals) | 33.709 | **43.085** | 43.118 | L2 43.1 +/- 1.0 | **HIT** |
| asoft (softmax) | 50.192 | **60.161** | 60.196 | L3 60.2 +/- 1.0 | **HIT** |
| body GEMV (prefill avg) | 211.578 | **211.858** | 213.755 | L4 [211.3, 213.9] | **HIT** |
| head GEMV | 34.439 | 34.448 | 34.593 | - | - |
| total | 430.405 | **450.107** | 452.248 | L5 [447.5, 452.5] | **HIT** |

5/5 frozen predictions hit. Reading:
- **Layout alone costs +19.70 ms/token (+4.58%)** for an 832-byte code shift (0x340) that changes no kernel code: act +9.38
  (I-cache conflict `lrintf` <-> `t64_swiglu`, now confirmed as the cause), asoft +9.97 (D-cache placement of the heap-allocated
  state; the mechanism is still a HYPOTHESIS, but layout is confirmed as the cause), norm +0.35, and smaller moves either way.
- **SOL6 kernel-attributable cost = +2.14 ms/token (+0.48%)**: body GEMV +1.897 ms (+0.90%; 120.64 -> 119.57 MMAC/s at the
  same layout) and head +0.145 ms (+0.42%). Every other stage is within +/-0.04 ms of the control.
- So the raw A/B's +21.8 ms/token is about 90% layout and 10% kernel. SOL6 is correct and slightly slower, not 5% slower.
- Consequence beyond SOL6: any harness or feature change that moves `main()` can swing ms/token by ~5% through I-cache/D-cache
  placement. Decoder A/B comparisons need a layout control (or a pinned hot-set layout) before a delta is attributed to a kernel.
  This feeds the code-placement / cache-control workstream (owner 2026-10-19 22:4x); a build gate is proposed in section 6.

## 6. Follow-ups this result justifies (proposals; none started)
- **Layout gate for decoder builds:** run `scripts/audit_icache_hotset.py --elf <decoder.elf> --baseline <accepted.json>`
  in the decoder builder and fail on any *new* caller/callee I-cache conflict, so a harness change cannot silently cost ~5%.
  The audit already flags the SOL6 `lrintf` <-> `t64_swiglu` edge statically.
- **Remove the per-element `lrintf` call from SwiGLU (and check softmax):** an inline round removes the call edge that the
  layout can break, and act (33.7-43.1 ms/token) plus asoft (50.2-60.2 ms/token) are the two largest CPU stages after GEMV.
  Predict, then measure at both layouts.
- **Pin the hot set:** link order or section placement for `e2e_core` + kernels so the hot closure is conflict-free by
  construction (code-placement workstream, owner 2026-10-19 22:4x; stage 1 ab789dd).
- **SOL5 contract fix:** port SOL6's modular VADDC + carry (or the `rb_scale_bound` startup check) into the SOL5 path, and fix
  the false "startup absolute-sum guard" comment. Real weights never hit the case, but the EDGE probe shows the bug on hardware.

## 7. How useful the manual Sol run was (owner ask 2026-10-20 14:1x; input for z-agent model_fit)
- **Correctness red-team: high value.** From source alone, Sol found a real SOL5 contract bug that 20 real-weight decoder
  sessions could never show (section 1, EDGE 5/5 on the console). Reviewing its claim also showed that our "startup absolute-sum
  guard" comment was false for this path.
- **Speed prediction: low value.** A static issue-count model (209 cycles/tile) got the direction wrong (+1.5% predicted, -0.4
  to -1.6% measured) and missed 8192x128 by ~35% because it ignored CPU-side per-call work. The ranges were honest and wide, so
  3/4 "HIT" says little. Only the console can settle speed claims.
- **Discipline: good.** Sol labelled every number ANALYTIC, stated "not a credible 2x candidate" up front and set its own
  abandon rule (<1% gain). In the follow-up thread (SOL7) it froze predictions before any console run (2f9bac5: 135.0
  [112,157]; 50035f3: SOL7-B) and published conditional bounds showing those schedules cannot reach 1.5x.
- **Cost on our side:** harness and adapter work (scale repack; our own worker misses d9d3ee6, e4315bc), 36 logged console sessions
  (58.6 min locked per `ab_runs/batch.log` + `slot{1,2,3}.log`, plus the 13:0x first attempts), and review. The bug find alone justified it.
- **Use it for:** source-level correctness review of kernels and contracts, and design proposals with pre-registered
  predictions that we measure. **Do not use it for:** speed estimates we act on before a console run.
