# SOL7: packed-byte affine INT4 GEMV, phase-2 design and frozen forecasts

**Status:** 2026-10-20, Lane H. Design + HOST identity checks only. No libdragon overlay has been assembled, no guest RSP instructions exercised, and no physical N64 test performed.

## Baseline, fixed contract and exact layout

- **MEASURED-PHYS, historical SOL5:** 120.662 body / 121.866 LM-head MMAC/s on the physical N64. Refer to `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`.
- **ANALYTIC:** target >=1.5x body = 180.993 MMAC/s. At 62.5 MHz, this allows <=176.8 equivalent RSP cycles per 8-output x 64-column tile (512 scalar MACs), including all waits.
- **HOST:** `sol7_layout.c` repacks canonical 8x64 tiles of 256 B into a byte-pair/row-lane format. For tile `t=g*(rows/8)+(row/8)`, byte `B[t*256+pair*8+(row%8)] = n[2*pair] | (n[2*pair+1]<<4)`, where n=w+8. Each tile remains exactly 256 B, weights remain 4 bits/weight, no additional scale overhead. Scale bytes are unchanged.
- **ANALYTIC:** This layout makes each eight-row pair available with one `LUV` (8 bytes, eight lanes). Unlike `LPV` (byte<<8), `LUV` presents positive `byte<<7` in 16-bit lanes (<=32640), avoiding signed-byte interpretation. `VMUDL LUV,#32` then yields the *upper nibble* exactly: floor(((B<<7)*32)/65536)=B>>4. The lower nibble is **not independently unpacked**.

## The activation-side exact algebra

For one two-column pair define codes `n0,n1 in [0,15]`, `B=n0+16*n1`, `a0,a1 in [-8191,8191]`, and `T=a1-16*a0`. Then:

```
B*a0 + n1*T = n0*a0 + n1*a1.
128*T = hi*65536 + lo, where -32768 <= lo <= 32767
V = LUV(B) = B*128  (unsigned positive 16-bit)
H = VMUDL(V, 32) = n1 (unsigned)
ACC = sum_pairs[ VMUDN(V,a0) + VMADH(H,hi) + VMADN(H,lo) ]
    = 128 * sum_pairs(n0*a0 + n1*a1)
D128 = ACC - 1024*sums[g]  = 128 * sum_cols( (n-8)*act )
Q = floor(D128*S/65536)    = floor(D*S/512).
```

Each pair needs one `VMUDL` to extract n1 and three multiply-accumulate VU issues after its operands are available. Precompute `a0,hi,lo` for each pair once per input 64-column group in the adapter. The 128x activation factor is deliberately consumed by the Q6 epilogue, so no intermediate rounded division by 128 occurs. `hi` is within approximately +/-272, and `lo` is signed16 centered. `D128` fits signed32 under the input contract, while intermediate ACC values are kept in signed48.

**Critical pipeline constraint:** `VMUDL` overwrites the 48-bit accumulator. Extract all eight high nibbles for a 16-column miniblock *before* beginning its 24-op MAC chain. Accumulate a miniblock in signed48, export ACC_LO/ACC_MD, then combine four miniblocks using low carry and high-word arithmetic. The uncorrected group total is bounded below 2^31 for all legal inputs (64*15*8191*128 < 2^31), but ***cross-group output prefixes are not guaranteed to fit signed32***. Output accumulation therefore uses modulo-16-bit high words, explicitly materializing VCO carry; do not use saturating `VADD` directly on the high output word.

**Scale epilogue:** Let signed32 D128 = 65536*h + l with h signed16, l unsigned16. `VMUDL(l,S)` produces floor(l*S/65536), and `VMADM(h,S)` adds h*S. The extracted ACC_LO/ACC_MD are the exact signed32 tile Q6 result. This 2-product epilogue supersedes SOL5's 4-product scale split. Signed floor is maintained even for negative D128.

## Host evidence

- **HOST:** `cc -std=c11 -O2 -Wall -Wextra -Werror sol7_layout.c sol7_host_test.c` passed all 1,232 exhaustive 16 weights x 7 activation boundaries x 11 Q15 scale cases (32 rows each), plus 3 randomized trials at each of the five shapes (512x512, 128x512, 1024x512, 512x1024, 8192x128). Total: 1,247 cases and 70,528 checked row outputs (39,424 exhaustive + 31,104 randomized).
- **HOST:** A further 137,984 independently varied two-nibble / two-activation / 11-scale combinations passed. `-fsanitize=address,undefined` passed both sweeps. The model tracks each pair's signed48 accumulator updates without clamping the ACC. It does not yet model the exact VSAR/VCO vector-register forwarding or packed-load lane/element permutation. Those require guest-level and/or real-console verification.
- **HOST caveat:** The randomized cases are not exhaustive legal-input proofs, and they do not by themselves establish libdragon assembler acceptance.

## Cycle-by-cycle static issue proposal

The script `sol7_schedule.py` generates `sol7_issue_schedule.csv`. One 16-column miniblock has 44 nominal RSP issue cycles:

| Issue cycles within miniblock | Scalar unit (SU) | Vector unit (VU) |
|---|---|---|
| 0–7 | 8 `LUV` (8B each) | 4-cycle startup overlap |
| 4–11 | remaining loads / 3 activation `LQV` | 8 `VMUDL` for n1; LUV operand >=4 cycles old |
| 12–35 | loop/pointer work as possible | 8 sets of `VMUDN/VMADN`, `VMADH`, `VMADN` |
| 36–37 | pointer work | `VSAR` ACC_LO, ACC_MD |
| 38–40 | loop/pointer preparation | dependency reservation |
| 41–42 | scalar work | partial-sum `VADDC`, `VADD` |
| 43 | miniblock branch | conservative boundary |

Four miniblocks = 176 issue cycles. The candidate epilogue reserves another 24 cycles for zero-point subtraction, Q6 scale multiply, VSAR, modular output low/high carry propagation, and output stores, totaling **200 optimistic modeled cycles per 8x64 tile before nonoverlapped DMA/command/control**.

**ANALYTIC, not source-proven schedule:** Consecutive `VMAD*` access ACC through the accumulation datapath without four independent stalls, mirroring SOL5's dependence chain. A vector-load consumer is scheduled >=4 cycles after issue; extracted high nibbles are not read early. Some proposed SU/VU pairs and the partial-reduction scheduling remain hypotheses until assembler and hardware validation. The CSV makes every slot auditable, including bubbles. DMA is asynchronous into alternate 1024-byte DMEM buffers; it is not assigned a fabricated per-transfer duration. The residual allowances below absorb exposed SP waits plus command/control uncertainty.

## Pre-registered performance, **ANALYTIC**, before SOL7 console measurement

These point predictions/ranges apply to the *SOL7 byte-pair/activation-affine variant*, including preprocessing and RSP dispatch amortized over each matrix. They are engineering intervals, **not empirical confidence intervals**, and must not be changed after observing console results. The listed residual is non-overlapped, wall-equivalent cycles per tile beyond the 200-cycle issue proposal.

| Shape | Residual cycles/tile | Point MMAC/s | Pre-registered range |
|---|---:|---:|---:|
| 512x512 | 37 | **135.0** | **112–157** |
| 1024x512 | 35 | **136.2** | **113–158** |
| 512x1024 | 41 | **132.8** | **110–155** |
| 8192x128 | 32 | **137.9** | **114–159** |

Equation: `throughput_MMACs = 62.5 * 512 / (200 + residual_cycles)`. The cap from this schedule with zero residual is 160 MMAC/s, so **this particular schedule does not satisfy the 1.5x target**. An additional >=23-cycle issue reduction plus essentially zero residual, or a more radical layout/compute factorization, would be necessary. This is not a lower bound over all legal INT4 implementations. It is a falsifiable candidate intended to validate the proposed arithmetic and expose the real DMA/control residual.

## Three top risks and inexpensive HIL falsifiers

1. **LUV data and VU signedness.** In a tiny guest test, load all 256 byte values via `LUV`, run `VMUDL(...,#32)`, DMA out both resulting vectors, compare all eight lanes with `B<<7` and `B>>4` bit-for-bit. Exercise address alignment, element0 and page wrap. Do not time until bit-exact.
2. **Three-product ACC forwarding and overflow.** Guest execute `VMUDN`, `VMADH`, `VMADN` sequences over edge signed activations and mixed signs, extract `VSAR`, compare all eight lanes against independent 48-bit host arithmetic. Include pair-to-pair accumulation and reset after nibble extraction. Never infer from Ares-only functional success.
3. **SP-DMA and command overhead.** Build exact old-format control and new byte-pair candidate with identical matrix/command segmentation; record command dispatch vs RSP compute + wait vs output drain without touching shared S5 paths. Use `sc64_session` <=15m and no busy AUX polling in timed windows. Stop immediately after any crash or AUX silence, preserve raw capture under the private SOL7 path. A/B 512x512 and one large-head case first.

## Evidence anchors

- **REPORTED primary:** SGI/Nintendo *RSP Programmer's Guide*, cover Version 1.1 / interior Revision 1.0 (1996), printed pp. 39, 43 (RSP issue/interlocks); 96–97 (SP DMA); 188 (LPV), 194–195 (LUV); 264–265 (VMADH); 270–271 (VMADN); 277–278 (VMUDL); 281–282 (VMUDN). The local-only corpus records exact PDF hash `6ec646ba9bd836af9aa30ae90099af55dbaf291fbd8b39ff8be5664ada3bd668`. No private source bytes have been copied into this repository.
- **REPORTED source-code:** `benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S` as currently pinned in Tensor64; inspect the `unpack_preloaded` and `ScaledGemv_Batch` labels. RSPQ integration remains subject to the installed libdragon SDK's exact `rsp_queue.inc` and ISA assembler conventions.
- **HOST source:** this folder's `sol7_layout.c`, `sol7_host_test.c`, `sol7_schedule.py`, `sol7_issue_schedule.csv`.

**Phase 3 (next):** write the complete libdragon `.S` and adapter within `sol7_gemv`; validate host-vs-guest VU exactness and source-level command ABI. No console benchmark until prediction commit has a permanent SHA and physical session ownership is acquired.
