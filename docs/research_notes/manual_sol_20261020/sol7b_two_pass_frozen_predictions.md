# SOL7-B (independent two-pass LPV design) and frozen predictions (2026-10-20)

**Variant ownership:** This is **SOL7-B**, an independent two-pass `LPV/VAND/VMUDN/VMADN` candidate. The existing SOL7-A (commit `2f9bac5`, `SOL7_DESIGN_AND_PREDICTIONS.md`) uses `LUV` plus activation-affine algebra, has its own earlier frozen predictions 135.0/136.2/132.8/137.9 MMAC/s and its own host/issue data. Do not mix either frozen forecast with the other variant. SOL7-A is the primary overlay-build target; SOL7-B is a preserved independent comparison and possible fallback.

**Lane:** H — Hardware & Execution. **Phase:** increment 1 of 2, host-only layout proof.
**Prediction state:** SOL7-B FROZEN on the commit containing this document, *before any SOL7 console run*. Do not update the predictions based on physical observations; append scores and a capture path later in a **new** results document if necessary.
**Scope:** only new files in `benchmarks/n64/sol7_gemv/` and `docs/research_notes/manual_sol_20261020/`. No upstream SOL5 modifications.

## Next two bounded increments

1. **IMPLEMENTED THIS TURN — layout feasibility and predictions.** Compare packed-byte load semantics to the SGI/Nintendo guide, implement a lossless four-bit/weight repacker and activation permutation, prove a two-pass integer decomposition against the canonical reference, make a cycle-indexed *analytic* issue schedule, run native host tests, and freeze four performance predictions. No SC64, no ROM.
2. **NEXT — assembly and isolated host/guest gates.** Under `benchmarks/n64/sol7_gemv/` only, adapt the SOL5 RSPQ overlay ABI and exact scale/output epilogue, implement a real VMUDN/VMADN two-pass loop, and build/disassemble it with the installed libdragon toolchain. Independently verify 48-bit ACC carry/VSAR behavior on randomized cases and boundary fixtures, plus activation permutation, host or Ares numerical parity and illegal register/resource hazards. Record actual instruction/dual-issue counts; if a conservative issue lower bound already precludes >=1.5x, report that instead of spending scarce console time on an uncompetitive ROM. No physical access in this second increment.
3. **Later, only after numerical acceptance:** Within a <=15-minute `sc64_session` and mandatory first-statement `t64_crash_recovery_install()`, single-host SOL5/SOL7 physical A/B. On crash or AUX failure, stop; do not retry. Raw captures stay under `/Volumes/NVM/Tensor64-Private/working/sol7_gemv/`, scratch under `/Volumes/NVM/AI Agent Runtime/tmp/sol7/`. Cite THIS prediction commit SHA in physical results.

## Candidate packing, exact algebra (HOST model + ANALYTIC device mapping)

For each 8-row x 64-column tile (256 bytes, unmodified bit budget), group its 64 columns into 32 pairs. The new byte offset in a 32-row DMA block is
`((r/32)*(cols/64)+g)*1024 + ((r%32)/8)*256 + pair*8 + (r%8)`.
The byte is `p=((w_even+8)<<4)|(w_odd+8)`. Each pair contains eight row bytes (8 bytes for eight lanes). Weights remain **exactly 4 bits each**; scales remain in canonical 2-byte-per-8-row/64-column-tile layout. The packer is `sol7_repack_codes` in `sol7b_two_pass_host.c`.

**REPORTED primary source:** SGI/Nintendo *Ultra64 RSP Programmer's Guide*, cover v1.1/internal rev1.0, printed pp.188 and 194–195: `LPV` widens eight consecutive bytes with original byte bits in 15..8; `LUV` instead positions them in 14..7. Printed p.48: VU loads execute on SU with three load delay slots, becoming consumable by the fourth following instruction. Printed p.39: SU/VU may dual issue but do not reorder around conflicts.

**ANALYTIC:** The lane value after `LPV` is `(uint16_t)p<<8`. Then
- `VAND F000` yields `4096*n_even`, interpreted **unsigned** (0..61440).
- `VAND 0F00` yields `256*n_odd`, interpreted **unsigned** (0..3840).
- Multiply each vector by a separately broadcast **signed** activation using `VMUDN` on the first column then `VMADN` on the remaining 31, retrieving full accumulator with `VSAR`.
- The two group sums are `A=sum_j 4096*n_even[j]*act_even[j]` and `B=sum_j 256*n_odd[j]*act_odd[j]`.
- Therefore `D=A/4096+B/256-8*sums[g]`, both divisions *exact*; then `floor(D*S/512)` for each tile is unchanged. The supplied full group sum is sufficient. The adapter only needs to permute 64 activations to 32 even positions followed by 32 odd positions; `sol7_permute_activations` provides the C function.

**REPORTED primary source:** SGI RSP guide pp.270–271, 281–282: `VMADN` and `VMUDN` are the unsigned fraction VS / signed integer VT partial-product mode, not `VMUDH` which adds products shifted by 16. Printed pp.315–316: `VSAR` reads the selected low/mid/high accumulator halfword, and also writes the corresponding accumulator segment from its VS input (do not destructively sample a live accumulation). **Risk:** actual 48-bit carry and sign extension across 32-bit bounds, clamping of VU destination, and subsequent exact vector reassembly remain to be proven by guest code. A native C int64 model cannot certify those hardware details.

**HOST verified:** `sol7b_two_pass_host.c` compiled with `cc -std=c11 -O2 -Wall -Wextra -Werror`, and independently with `-fsanitize=address,undefined`; 1,232 exhaustive cases (16 signed INT4 values × 7 activation boundaries × 11 scale boundaries) plus three random runs across each of five shapes (512x512,128x512,1024x512,512x1024,8192x128): **70,528 matching row outputs**, zero sanitizer faults and guard corruption. Maximum observed mathematical accumulator magnitude **16,104,161,280**, below signed 48-bit range. No host test claims RSP execution, and no SOL7 physical measurements exist.

## Cycle-level *analytic* schedule: not an executable overlay

Generated `benchmarks/n64/sol7_gemv/sol7b_two_pass_schedule.csv` contains one row per issue cycle, with SU/VU and assumption. Source: `sol7b_two_pass_schedule.py`.

- Cycles **0–3**: SU four `LPV` preload instructions (VU idle). **4–67**: 32 high-mask `VAND` and 32 `VMUDN/VMADN`, with SU preloading the next four pairs during each four-mask batch. Each MAC is four cycles after its mask; mask is at least four cycles after its packed load.
- Cycles **68–70**: conservative accumulator latency gap. **71–73**: three `VSAR` extractions (low/mid/high) for high half.
- Cycles **74–77**: SU four `LPV` preload instructions; **78–141**: 32 low-mask `VAND` and 32 `VMUDN/VMADN`; **142–144**: conservative latency gap; **145–147**: second three `VSAR`.
- Cycles **148–187**: **40 explicit *reserved*, not implemented, VU slots** (20 for exact 48-bit reassembly and full-sum correction, 16 for Q15 floor epilogue, 4 for output accumulation). The 40 slots are a speculative budget, **not a proven implementation**, and DMA/command/waits are excluded.
- The schedule has **64 vector MAC + 64 vector masks + 6 VSAR + 40 reserved slots**, plus **64 packed loads on SU**. `LPV` re-reads each byte twice from DMEM but does not double cartridge/SP DMA traffic. RSPQ command setup, 1 KiB double-buffered SP DMA, cache coherency, per-group activation loads, loop-control slots, interlocks and output DMA require **additional wall time**. The schedule cannot establish dual issue without assembly and physical validation.

**ANALYTIC conditional bound:** In this two-pass unpack family, 64 VU MACs and 64 VU masks alone occupy >=128 vector issue slots per tile. The 188-cycle schedule with reserved epilogue would cap throughput at 62.5 MHz ×512/188 = **170.2 MMAC/s before any waits**, below the 181 MMAC/s target. A 1.5× variant would require cutting at least 12 scheduled cycles *plus* all exposed transfer/control overhead, or a different approach that fuses extraction and exact arithmetic. This is not a proof that every legal INT4 kernel is limited.

## Frozen pre-console predictions: the SOL7-B two-pass candidate

**ANALYTIC only**, a SOL7-B preregistration with subjective engineering ranges, not statistically estimated confidence intervals. Convert RSP-clock-equivalent cycles per tile using `MMAC/s = (62.5*512)/cycles`. Baseline SOL5 is **MEASURED-PHYS previously**, 120.662 MMAC/s body and 121.866 head (see 2026-10-15 SOL5 report).

| Shape | Center MMAC/s | Range MMAC/s | Implied center cycles per 512 MAC | Basis/uncertainty |
|---|---:|---:|---:|---|
| 512x512 | **137** | 115–160 | 233.6 | 188 speculative issue slots + ~46 completion/control |
| 1024x512 | **139** | 116–162 | 230.2 | Larger row batch slightly amortizes control |
| 512x1024 | **132** | 109–157 | 242.4 | Twice as many K groups increases group transitions |
| 8192x128 | **140** | 115–167 | 228.6 | Large-row/short-K control amortization; head may differ |

**ANALYTIC:** Predict only ~1.1–1.16× improvement, **not** the requested >=1.5× yet. If the actual epilogue requires >40 additional VU cycles, or two-pass DMEM pressure causes interlocks, the lower edge or regression is plausible. The four rates are frozen for this candidate before any physical run, regardless of whether it proceeds to hardware.

## Three critical unmeasured assumptions and cheapest probes

1. **48-bit accumulator behavior:** `VMUDN/VMADN` signed-T/unsigned-S multiplication, full carry into ACC47:32 when the running sum crosses +/-2^31, `VSAR` non-destruction after final MAC and no meaningful dependence on clamped VU destinations. Test just one 8x64 tile, max-`w` and max-`act` boundaries and sign-alternating cancellation, comparing three VSAR halfwords to int64 oracle.
2. **LPV and lane mapping:** eight-byte block lane ordering/endianness, `VAND` masks, and assembler element specifiers. Test a single aligned packed block encoding lanes with eight different nibble pairs; read vector register back and compare exact expected 16-bit lanes.
3. **Throughput/interlocks:** SU/VU dual issue on the actual interleaving, packed-load use after three slots, 1 KiB double-buffered SP DMA vs two DMEM passes, RSPQ per-command overhead and final DMA fence. Build a command-only / DMEM-only / DMA-inclusive comparison under the one shared `sc64_session` after correctness; use exact independent physical captures and phase ticks. No active hardware session occurred during this design increment.

## Provenance and limitations

Source-of-truth files: SGI/Nintendo RSP guide (original URL https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf; version marker v1.1/inside rev1.0; original cached privately at `/Volumes/NVM/n64-research`, not copied), installed libdragon overlay syntax, `benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S`, `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`.

**No SOL7-B .S assembled, no emulator tested, no ROM built, no N64 run, and no claim of physical improvement.** The reserved epilogue must be written and checked in increment 2.
