# RSP low-bit weight formats: exactness, cycles per 8 MACs, Tick ms/token (b-5fbif.6)

Status: Ares and silicon both measured. Eleven of 15 variants match the host dot products on both; the same four legacy W4 variants fail. This is a kernel result, not end-to-end Falcon ROM parity.
ROM: benchmarks/n64/rsp_weight_format_bench/rsp_weight_format_bench.z64 (the existing bench, extended with 8 GEMV variants and an MPEG probe).
Slab: 8 rows x 128 columns = 1024 MACs, x in [-256, 255]. ABBA timing over 16/64 repeats.
Tick: codesign/event_sim/quant_decode_cost.py token_row, Falcon-H1-Tiny-90M-Instruct, context 64. The measured cyc/MAC replaces the anchor; Tick's g32 epilogue (0.0547 cyc/MAC) is added. Reference: w4_g32_rsp = 3725.4 ms/token (RSP 833.8 / PI 2629.2), reproduced.
Raw data: /Volumes/NVM/Tensor64-Private/results/rsp_lowbit_formats/ares_20261118T011142Z.log and table_ares.md. Silicon: `sc64_20261118T0512Z/capture.log` under the same directory (ROM SHA-256 `c1c8642cf5f010a4dc8f89da8eaca1855cdf0cd67c9429995451314d175d963c`). The capture reached END with four expected legacy-W4 errors.

## Ares and silicon

Exactness was the same on both. The Tick column is a model using the silicon kernel rate; it is not a measured token time or a usable price for the inexact variants.

| variant | format | bits/w | exact | Ares cyc/8 MACs | Silicon cyc/8 MACs | Tick ms/token (RSP / PI, bound) | kernel |
|---|---|---|---|---|---|---|---|
| w16 | int16 Q15 | 16 | y | 1.429 | 1.427 | 10461.5 (268.9 / 9365.3, pi) | lqv |
| w8_lpv | int8 | 8 | y | 1.428 | 1.426 | 5787.3 (268.8 / 4691.2, pi) | lpv |
| w8_luv | uint8 | 8 | y | 1.43 | 1.427 | 5787.3 (268.9 / 4691.2, pi) | luv |
| w4_serial | uint4 | 4 | n (max_err 15929) | 4.914 | 4.912 | 3725.4 (973.7 / 2629.2, pi) | vmudl unpack interleaved with MACs (old) |
| w4_grouped | uint4 | 4 | n (max_err 13087) | 2.79 | 2.788 | 3725.4 (587.1 / 2629.2, pi) | vmudl unpack interleaved with MACs (old) |
| w4_swpipe | uint4 | 4 | n (max_err 18723) | 3.075 | 3.076 | 3725.4 (639.4 / 2629.2, pi) | vmudl unpack interleaved with MACs (old) |
| w4_dualfill | uint4 | 4 | n (max_err 13087) | 3.288 | 3.289 | 3725.4 (678.2 / 2629.2, pi) | vmudl unpack interleaved with MACs (old) |
| w4_bat | uint4 | 4 | y | 3.174 | 3.171 | 3725.4 (656.8 / 2629.2, pi) | vmudl unpack per 16-col batch, vsar spill |
| w4_xd | uint4 | 4 | y | 1.572 | 1.583 | 3725.4 (367.7 / 2629.2, pi) | in-place luv fields, radix-folded x, 1 vand/2 cols |
| w2_xd | uint2 | 2 | y | 1.821 | 1.819 | 2556.8 (410.7 / 1460.7, pi) | in-place luv fields, radix-folded x, 3 vand/4 cols |
| w3_vcc | uint3 | 3 | y | 6.951 | 6.952 | 3141.1 (1344.8 / 2045.0, pi) | 2-bit in-place plane + hi bit via scalar ctc2 VCC, vmrg |
| t_vcc | ternary 2-bit masks | 2 | y | 7.081 | 7.083 | 2394.5 (1298.4 / 1185.5, rsp) | scalar lhu+ctc2 P/N masks, 2 vmrg/col |
| t5_bat | ternary 5 trits/byte | 1.625 | y | 2.906 | 2.905 | 2062.6 (538.0 / 966.4, pi) | luv + vmudl base-3 magic split, x folded |
| w4_cmp | companded 4-bit s*(abs(s)+4) | 4 | y | 7.172 | 7.170 | 3725.4 (1384.6 / 2629.2, pi) | vsub/vabs/vadd/vmudh decode per batch |
| w4_bfp | uint4 + 2^e per 32 cols | 4.5 | y | 4.143 | 4.140 | 3742.4 (762.7 / 2646.2, pi) | per-batch vmudh by 2^e (block float) |

MPEG ops: 1.061 silicon vs 1.062 Ares RSP cyc/op issue (128-op loop). Silicon agrees with the Ares oracle in all six cases: vmulq match; vmacq match; vrndp match; vrndn match; vrndp16 match; vrndn16 match

Exact = every row's 32-bit dot product equals the host reference. Bits/w counts in-stream data only; Tick adds fp16 scales per group (g32) or per row.

## Findings

- The existing w4_serial/grouped/swpipe/dualfill kernels are inexact (max_err 13k-19k). Their vmudl unpack *sets* the accumulator, which wipes the running vmadh sum. Their cycle counts are not valid prices. The Tick anchor 0.518 is a different kernel (ScaledGemv_Batch) and was not rechecked here.
- VU logical, add and select ops (vand, vmrg, vsub, vabs, vadd) write ACC[15:0]. A MAC at bit 0 (vmadn) is corrupted by them. MAC at bit 16 with vmadh instead; the ACC[15:0] writes then never carry into the result.
- Best exact W4 is w4_xd at 1.57 cyc/8 MACs. That is 2.0x faster than batched unpack (w4_bat, 3.17) and within 10% of W8/W16 (1.43). Trick: luv gives b<<7, prefix vand masks keep each field in place, and the activations are pre-folded per column so no shift multiply is needed.
- Every format at or below 4 bits except t_vcc is PI-bound on Falcon, so ms/token follows bits/weight. Compared with the 3725.4 ms reference: t5_bat 2062.6 ms (-45%), t_vcc 2394.2 ms (-36%), w2_xd 2556.8 ms (-31%), w3_vcc 3141.1 ms (-16%).
- The 5-trits-per-byte decode (t5_bat) runs at 2.91 cyc/8 MACs. It splits base-3 with vmudl and the magics 21846/7282/2428/810 (exact for q<=242), then folds x'_k = x_k - 3x_(k-1) so the MACs consume the partial quotients directly.
- Scalar-fed VCC (lbu/lhu + ctc2 per column, then vmrg) costs about 7 cyc/8 MACs. That makes t_vcc RSP-bound (1298 ms RSP vs 1185 ms PI). Use VCC only for sparse hi-bit planes; t5_bat is the better ternary kernel.
- Companded 4-bit (level s(|s|+4), with s = q-8) costs 7.17 cyc/8 MACs but stays hidden under PI on Falcon (RSP 1385 < PI 2629 ms). Non-uniform 4-bit is free at token level.
- Block-float 2^e per 32 columns: 4.14 cyc/8 MACs and exact. Exponent bytes add 17 ms/token.
- MPEG ops VMULQ/VMACQ/VRNDP/VRNDN issue at 1.06 cyc/op in Ares, and all six dumped cases match the Ares-semantics oracle (lowbit_table.mpeg_oracle). All six also matched on silicon.
  - Uses: VRNDP/VRNDN are a sign-conditional add of a 16-bit (or <<16) term in one op, good for round-half-away or a sign-dependent bias. VMULQ is s16xs16 with round toward zero, giving a 12-bit (&~15) output.
  - None of them adds a product to ACC, so they do not replace vmadh in a GEMV.

## RSP compute-flexibility inventory (ISA + microcode)

- **VU lanes and accumulator.** 8 lanes x 16 bits, with a 48-bit accumulator per lane. The vt operand can be broadcast per element: whole, quarter, half or scalar.
- **Multiplies.** vmudl (u·u>>16), vmudm (s·u), vmudn (u·s), vmudh (s·s<<16), vmulf/vmulu (fraction, rounded).
  - Every "mul/mud" op SETs ACC; only vmad* accumulates.
  - The VU has no variable shift, so shifts are multiplies by 2^k or in-place fields.
- **ALU.** vadd/vsub, vaddc/vsubc (VCO carry), vabs (apply sign), and vand/vor/vxor/vnand/vnor/vnxor. All of them write ACC[15:0].
  - vsar reads ACC HI/MD/LO without clamping. This is the batched-spill primitive: vsar MD/HI, then vaddc/vadd into a 32-bit vector sum.
- **Select and compare.** vlt/veq/vne/vge/vcl/vch/vcr set VCC. vmrg selects per lane on VCC, and it also writes ACC[15:0].
  - ctc2/cfc2 move VCC/VCO/VCE to and from the scalar unit. This lets scalar bytes become lane masks at about 3 instructions per column.
- **Reciprocal.** vrcp/vrcpl/vrcph and vrsq/vrsql/vrsqh are table-based 1/x and 1/sqrt, useful for norms and softmax.
- **Loads and stores.**
  - lqv/lrv: 16 B. ldv/llv/lsv/lbv: 8/4/2/1 B into one element.
  - lpv: s8<<8. luv: u8<<7. lhv/lfv: alternate bytes <<7. ltv/stv: 8x8 transpose.
  - Matching stores: spv/suv/shv/sfv.
  - lpv/luv are the free 8-bit unpack. Smaller fields need masks or multiplies.
- **MPEG ops.** VMULQ/VMACQ/VRNDP/VRNDN, semantics as above. Probed here: all six cases match the Ares oracle on silicon.
- **Scalar unit.** 32-bit MIPS without mult/div. It dual-issues one SU and one VU op per cycle, so byte-mask feeds (ctc2) cost SU slots, not VU slots.
- **Memory.** IMEM is 4 KB (1024 instructions), which caps unrolling; every kernel here fits. DMEM is 4 KB.
  - SP DMA moves RDRAM<->DMEM in 8-byte units. 2048 B/slab costs about 342 cyc in Ares (the DMA lines in the log).
- **Absent.** No 8-bit lane mode, no popcount, no byte shuffle (only element broadcast and lane-wise loads).
  - Packing two activations per lane is ruled out: the 48-bit accumulator per lane cannot keep two products separate once a column sum exceeds 2^16.
