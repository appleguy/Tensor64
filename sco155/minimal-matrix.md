# SCO-155 minimal experiment matrix

**JUDGMENT / PHYS proposal.** Conditional on correctness and separate Lead console admission; no run authorized here. See report.md for definitions, addresses, timing boundaries and limitations.

| Panel and purpose | Conditions | Sizes / workload | Orderings and state | Repetitions |
|---|---|---|---|---|
| T: PI vs SP contention | P; D; P→D; D→P; P∥D; matched N | L=1,024 and 8,192 B. k(L) fixed from pilot so isolated D lasts about 1–1.25×P(L). | Drain first; overlap launches P-first / D-first in alternating blocks. Serial arrows mean finish the first job before starting the second. | r per condition per L; each launch order represented r/2 times in overlap. |
| B: SP DMA vs compute | D_B; C; D_B→C; C→D_B; D_B∥C; matched N | 1 KiB DMA scratch; M=1 group; choose fixed k,j for approximately equal isolated service. CPU feeds D_B while RSP runs C. | Safe, disjoint live DMEM regions. Alternate DMA-first / compute-first launch; same DMA driver and compute bodies in controls. | r per condition; split overlap orders evenly. |
| U: CPU interference | P; D; C; P∥D, each with F/U/W CPU activity; CPU-only F/U/W | Use T's 8 KiB P/D and B's C. F=cached streaming loads, U=uncached 64-bit loads, W=uncached 32-bit stores. | Compare with quiet Q baselines already in T/B; distinct RDRAM traffic buffers. P∥D launch order balanced. | r per activity×target, plus r per CPU-only job. |
| I0: production controls, cold/steady | R_A; R_S; N | M=1,2,4,8; q=1 and q=16 row blocks. | Same RDRAM addresses, input values and cache ownership as integrated panel; no PI in R_A/R_S. | r per command×M×q. |
| I1: integrated cold start | P-current→R_A | 8 KiB weights; M=1,2,4,8; q=1 | Empty pipeline. There is no next block to overlap; count first PI fill and final output completion. | r per M. |
| I2: integrated steady candidate | Per-block serial PI→R_A; next-block PI∥current R_A | M=1,2,4,8; q=16, two alternating 8 KiB RDRAM weight buffers | Include initial fill and final drain. Alternate whether scheduler submits ready consumer or next PI first; never consume an incomplete PI target. | r per schedule×M; balanced launch order for overlap. |
| I3: PI stream control | 16 back-to-back P(8 KiB), no SP/RSP compute | Same cartridge sequence and two RDRAM destinations as I2 | Same host scheduler and ownership preparation | r; reuse across M only if byte sequence and host work are identical. |
| Reference / observer check | P(64 KiB); timer/descriptor N; sparse vs denser endpoint observation | Same accepted-reference layout if available; no timing-register changes | Opening/closing reference per outer block; observer-density check at 8 KiB and integrated M=8 | Eight pilot blocks; repeat checks in confirmation. |

**JUDGMENT:** r = eight pilot outer blocks, then a fixed confirmation normally at least 20, sized from paired variance. Alternate launch order and buffer-role layout over four blocks; do not multiply by an extra full factorial. N matches descriptors/submit/wait without data DMA or MACs.
