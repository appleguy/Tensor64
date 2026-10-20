# Code placement, code size, I-cache and cache-control workstream, stage 1 (2026-10-19, Sonnet medium, lane H/C)

Owner request (verbatim): "Include a workstream to optimize code placement, size, icache and cache control generally".
Scope: host-only. No console, SC64, USB or SD was touched; no ROM was built or committed. Evidence labels: **MEASURED-PHYS**
(console), **STATIC** (ELF analysis, exact for addresses, blind to dynamic hot spans), **ANALYTIC** (my arithmetic, not measured),
**HOST** (host-side proof). Nothing here is a physical claim except the 2026-10-19 MoE alias result it starts from.

## 1. Hot-set audit tool (deliverable 1)

`scripts/audit_icache_hotset.py` (new; `check_icache_alias.py` kept as the pair gate). From an ELF it takes decode roots
(`e_step`, `attention`, `gemv_with_quant`, `t64_norm_quant`, `t64_quantize_act`, `t64_swiglu`, `t64_kv_store`, `rsp_gemv/key/val`,
`cpu_key/val`, MoE `t64_moe_ffn_override`/`route_pick`/`issue_expert`/`do_linear`/`moe_issue`/`t64_moe_after_layer`), adds the
transitive `jal` callees from `objdump -d` minus a cold-path regex (printf, malloc, telemetry, assert, exception, cart/dfs,
sc64aux), and reports sizes, distinct 32 B lines vs 512, every pairwise line conflict (`index = (addr>>5) & 511`), and which
conflicts are **call edges** (caller and callee share lines: the ping-pong kind). `--baseline FILE` fails only on new call-edge
conflicts; `--exit-on-any-conflict` is the strict mode. Test: `scripts/test_audit_icache_hotset.py` (v2.2 ELF must flag
`attention:lrintf` as a call-edge conflict; passes).

Results, read-only (STATIC; whole-function granularity, so footprints are upper bounds):

| ELF | hot fns | hot bytes | lines used / 512 | lines shared by ≥2 fns | call-edge conflicts (shared lines) |
|---|---|---|---|---|---|
| ROM A control (`rep1_control`) | 33 | 18,268 | 451 (88%) | 109 | `lrintf`:`t64_swiglu` 8; `rsp_gemv`:`rspq_flush` 2; `rsp_val`:`rspq_wait` 1 |
| X5 build 24 (`b24_s1`) | 33 | 18,644 | 461 (90%) | 109 | `lrintf`:`t64_swiglu` 8; `rsp_val`:`rspq_next_buffer` 6; `rsp_val`:`rspq_flush` 2 |
| MoE v2.3 (`build_v23_r1p2`) | 44 | 25,476 | 511 (99.8%) | 279 | `lrintf`:`t64_swiglu` 8 |
| MoE v2.2 (bad link order, control for the tool) | 44 | 25,476 | 507 | 285 | **`attention`:`lrintf` 8**; `memset`:`t64_moe_ffn_override` 1 |

Findings:
1. The tool reproduces the known +67 ms bug (v2.2 `attention`:`lrintf`) and shows it is gone in v2.3.
2. **New, unmeasured:** in all three shipped ELFs `t64_swiglu` (0x80014200, 0xab8 B) shares 8 lines with `lrintf` (0x80000870): its
   `jal lrintf` at 0x80014938 sits inside the aliasing window 0x80014860-0x8001495f; the other four call sites (0x14310, 0x14508,
   0x145c8, 0x14708) do not. Whether 0x14938 is on the executed 4-wide loop path is unresolved statically. Bound (ANALYTIC): the
   v2.2 penalty was ~260 ticks/element; ROM A runs 3 layers × F=1024 = 3,072 exps/token, so the worst case is 3,072 × 260 ticks
   = 17 ms, one site of four ≈ 4 ms. Counter-evidence: ROM A `act` measured 33.6 ms, 9.5 ms *below* SIM, so a large penalty is unlikely.
   Treat as 0-4 ms, most likely ~0, until probe 2 decides.
3. MoE footprint at function granularity fills every line (511/512); `attention`:`t64_moe_ffn_override` share 70 lines in v2.3. They
   alternate per layer (phase conflict: ~70 lines refilled twice per layer, ANALYTIC ≲0.2 ms/token), not per element, so they are
   benign next to the call-edge kind. This is why the guard keys on call edges, not on raw overlap.
4. Libdragon `rspq_*`/`rdpq_*` and `__ieee754_sqrtf`/`sqrtf` occupy lines but run once per op or per norm; low weight.

Limit: static closure cannot see `jalr` targets (the RSP backend vtable) or which span of a 2-3 KB function is hot. An **Ares PC
histogram** (EMULATOR-FUNCTIONAL: which lines are touched, never timing) would give true hot-line sets cheaply; recommended next.

## 2. Code placement and size plan (deliverable 2)

Linker facts: libdragon `n64.ld` places `*(.text) *(.text.*)` in input order (`/Users/tech/.local/share/n64-toolchain/mips64-elf/lib/n64.ld:32-38`),
so link order is the only placement control today, which is exactly what bit v2.2.

1. **Remove the libm call from the exp loop (cheapest, permanent).** `t64_expf` (`benchmarks/n64/kernels/t64_kernels.h:95`) uses
   `(int)lrintf(y)`. Inline round-to-nearest-even: `t = (y + 12582912.0f) - 12582912.0f; n = (int)t;` (1.5·2^23 trick; needs no
   `volatile` at `-O2 -fno-fast-math`, check the disassembly). **HOST proof, exhaustive:** over all 2,237,267,970 float32 inputs
   x ∈ [-86, 87] (every value reaching `lrintf`, after the existing clamps) the inline form equals `lrintf(y)`, 0 mismatches
   (`/Volumes/NVM/AI Agent Runtime/tmp/sonnet-codeplacement/rint_eq.c`, 3.7 s). So output is byte-identical by construction.
   Removes the call from `attention` and `t64_swiglu`, deletes the `lrintf` conflict class, and saves call overhead:
   ANALYTIC 0-2 ms/token (≈15k exps/token × ~0-12 PCycles). Not applied to committed kernels (owner's tree is shared and the
   byte-identical ROM oracle is the gate); apply with the next ROM A/X5/MoE rebuild.
2. **Hot section.** Add `-ffunction-sections` (confirm libdragon's `N64_CFLAGS` already has it; `.text.<fn>` symbols suggest yes) and a
   local copy of `n64.ld` with `*(.text.t64_hot_*)` and a named list placed *before* the generic rule, ordering the decode loop bodies
   (norm_quant, quantize, swiglu, vec_add, kv_store, attention, gemv_with_quant, linear, rsp_gemv/key/val) contiguously and
   page-colored so they tile the 16 KiB index space without overlap. libm/libdragon objects can be pinned by
   `*libm.a:*lrintf*(.text*)`. Whole-function hot bytes today are 18.3-18.6 KiB (ROM A/X5), above 16 KiB, so zero overlap needs
   either a trimmed set (cold tails split out via `__attribute__((cold))`, error paths to `.text.unlikely`) or accepting overlap only
   between phase-alternating functions (finding 3). MoE needs real pruning: `t64_moe_ffn_override` is 3.8 KB, `e_step` 3.2 KB.
3. **Size levers (all ANALYTIC until built):** `-Os` for cold/once-per-token files (hwtelemetry, load/emit); keep `-O2` for kernels;
   `-fno-unroll-loops` on non-kernel code; replace `sqrtf` wrapper with `__builtin_sqrtf` + `-fno-math-errno` (drops two libm
   functions, 0x1fc B); `t64_swiglu` 4-wide unroll with four inlined exp bodies costs 2.7 KB, a 2-wide variant halves it but may cost
   loop-overhead cycles: needs the probe. Any change must keep output byte-identical (rounding site is; reordering is by construction).
4. Prototype not built here (cheap only with a ROM builder run; left to the next ROM rebuild so the oracle runs once).

## 3. D-cache and cache control (deliverable 3)

Facts (primary sources in table): 8 KiB, direct-mapped, write-back, 16 B lines, index VA[12:4]; I-cache 16 KiB, 32 B lines, VA[13:5];
CACHE 0x0D Create_Dirty_Exclusive avoids the refill read but evicts any dirty victim; 0x11 discards without writeback; CACHE on KSEG1
is undefined; no published fixed cycle counts for 0x0D/0x11/0x15 (needs measurement).

`e_state` (`e2e_core.h:58-60`) offsets mod 8 KiB (ROM A, F=1024): `x`0, `n`2048, `q`4096, `k`6144, `v`6656, `a`7168, `o`1024,
`gate`3072, `up`7168, `ff`3072, `down`7168. Conflicts are by base-relative offset, independent of the allocation base:
`gate` and `ff` map to the same 4 KiB of sets, `o` overlaps `x`/`n`, `up`/`down`/`a` overlap.
- `gate` vs `ff`: looks like a ping-pong but the 4-wide loop (`swiglu.c:5-26`) loads one gate line and one up line, spends ~4 exps,
  then stores one ff line. The gate line is dead before ff evicts it, so the conflict adds **no** reloads (STATIC reading; the
  equal-cost-per-F of X6 at F=1344, where gate/ff no longer alias, agrees: +0.035 vs 0.033 ms/F). Not a candidate.
- **Candidates (ANALYTIC; R = refill cost 8-9+M PCycles, M unmeasured; assume 30-50 PCycles/line):**

| # | Candidate | Mechanism | Expected ms/token | Risk |
|---|---|---|---|---|
| D1 | CDE on `ff` (fully overwritten by swiglu) | skips 16 B refill; 768 lines/token | 0.2-0.4 | needs 16 B alignment, all 4 floats written (true in the 4-wide loop; tail needs care) |
| D2 | CDE on `n` (rmsnorm output, 2 KiB ×2/layer) | 384 lines/layer-pair ×3 | 0.1-0.3 | same |
| D3 | Replace writeback-invalidate with invalidate-only for DMA-in buffers; writeback-only for clean-after-use | fewer dirty-line writebacks | 0-0.2 | correctness around RSP DMA |
| D4 | Uncached (KSEG1) reads of RSP outputs | rejected: loses 16 B bursts | negative | n/a |
| D5 | Move `o`/`x`/`n` bases so hot pairs do not alias | removes conflict misses between residual `x` and `o`/`n` in `t64_vec_add`/norm | 0-0.5 (unknown until Ares/probe shows real misses) | layout change shifts RDRAM high-water |

Total ≈ 0.3-1.0 ms/token (≤0.25% of 430 ms): D-cache work is a long tail, **I-cache placement is the large-variance lever**
(+67 ms seen, +25 ms from GEMV overlay choice). Do D1/D2 only inside a probe first.

## 4. Physical probe plan (deliverable 4; NOT run; predictions to be frozen in a separate JSON before any run)

All ROMs: `t64_crash_recovery_install();` first in `main()`, link `crash_recovery.o` + `sc64aux.o`, run only inside
`with sc64_session(...)` per `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`, CP0 Count timing, strict CRC of results, AUX reboot on exit.

- **P1 I-cache alias penalty curve.** Two functions A (loop body, 8 lines) and B (4 lines) alternated in a loop of 10,000
  iterations, B placed with aligned sections so it overlaps j = 0, 1, 2, 4, 8 of A's lines (also a 16 KiB-offset control that must
  equal j=0). Draft prediction: ticks/iter = base + 2·j·r, with r = refill cost per line ≈ 20-65 ticks (derived from the v2.2
  +260 ticks/element over an assumed 2-5 conflicting lines each way). Cheap, answers the model term. Success: linear in j, 16 KiB-offset control within 1% of j=0.
- **P2 Hot-set placement on/off, real decode.** ROM A control built twice from identical source: (a) current link order, (b) inline
  rounding + hot-section order. Interleave 3 reps each, same session. Draft prediction: Δ total −0 to −3 ms/token (95% interval −6 to +1),
  `act` stage unchanged ±0.5 ms if the 0x14938 site is cold, −4 ms if hot; token id + logits CRC identical. Stop if CRC differs.
- **P3 D-cache CDE and aliasing for one buffer.** 4 KiB `ff`-like buffer written fully: (a) plain stores cold, (b) CDE + 2×SD per
  line, (c) plain stores to a destination 8 KiB from a live source (conflict) vs 8 KiB+16 B (no conflict), each after
  `hit_writeback_invalidate`. Draft prediction: (b) saves 256 × (R−C) = 0.1-0.25 ms; (c) conflict case ≥ 2× no-conflict for a copy loop.

## 5. Builder guard and SIM note (deliverable 5)

Guard (proposal, nothing wired): every ROM builder (`build_*` scripts, ROM A/X5/MoE) runs
`audit_icache_hotset.py --elf <elf> --baseline <family>.accepted.json` after link and fails on any new call-edge conflict; the baseline
JSON is seeded from the table above (`rsp_gemv:rspq_flush`, `rsp_val:rspq_wait`, etc. as accepted; `lrintf:t64_swiglu` accepted only until P2 or the inline-rounding change lands) and the full JSON
report is stored in the build receipt next to the ROM hash. The pair gate `check_icache_alias.py attention:lrintf` stays as a fast belt-and-braces check.
Roots come from the stage list so a new kernel is covered by default.

SIM note: add a code-layout term `ms = Σ_pairs loops_iter × j_pair × 2r`, zero for non-call-edge pairs, with `r` fit from P1 and
held out against P2; until then report layout as an **uncertainty term, not a fitted one**: a link-order change moved ROM
totals by up to +67 ms and GEMV overlay choice by ~25 ms, both far outside the SIM's current ±8% band, so held-out ROMs must record
the audit JSON as a calibration covariate. Do not tune SIM to the v2.2 point alone.

## Sources

| # | Source | Locator | Supports |
|---|---|---|---|
| 1 | NEC VR4300 User's Manual, 7th ed. 2000 | §11 Cache Architecture; §16 CACHE op table pp.402-405; §4.6.6-4.6.8 | cache sizes/lines/index, CACHE 0x0D/0x11/0x15 semantics, D-miss 8-9+M PCycles |
| 2 | MIPS R4300 Rev 2.2 spec, 1995 | Appendix A.3.1 | cache organization |
| 3 | `docs/research_notes/2026-10-10_vr4300_cache_optimization.md` | §§1-4 | table of I/D geometry, CDE state machine, no published CACHE latencies |
| 4 | `/Volumes/NVM/n64-research/skills/n64-vr4300-cache-management/SKILL.md`; `n64-cache-and-dma-coherency/SKILL.md` | whole files | CACHE ops, KSEG1 undefined, DMA coherency rules |
| 5 | `docs/research_notes/2026-10-19_heldout_c_moe_build_receipt_v1.md` | lines 119-124 | v2.2/v2.3 alias check, link order fix |
| 6 | `docs/research_notes/2026-10-19_heldout_rom_a_physical_results_v1.md` | totals, stage residuals | ROM A act 33.6 ms, per-F cost (MEASURED-PHYS) |
| 7 | ELFs under `/Volumes/NVM/Tensor64-Private/working/` (`heldout_rom_a_x6_sd_v1/.../rep1_control`, `heldout_x5_pingpong_v2/captures/20261019_b24_s1`, `heldout_c_moe_v1/build_v23_r1p2`, `captures/20261019_v22_r1p2_s1`) | `nm -S`, `objdump -d` | audit table, jal sites (STATIC) |
| 8 | `benchmarks/n64/kernels/t64_kernels.h:95`, `kernels/swiglu.c`, `e2e_decoder_v1/e2e_core.h:58-60`; `.../mips64-elf/lib/n64.ld:32-38` | as cited | exp loop, e_state layout, linker rule |
