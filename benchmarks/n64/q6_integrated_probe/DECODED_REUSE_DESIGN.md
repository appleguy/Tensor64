# Q6 decoded-weight reuse candidate

**HOST / UNCLEAN design and build notes.** The pinned baseline assembly remains
`rsp_multipos_q6.S`; the candidate is the new
`rsp_multipos_q6_reuse.S`. Integrated command A is the baseline overlay. The
opt-in R command selects the candidate overlay in the same ROM.

## Schedule and state

For each 32-row group, the candidate clears one 32-byte partial-dot buffer per
position. Position zero uses the existing `MP_DOT` reservation. Positions 1
through M−1 use the unused tail of the 1 KiB activation reservation, beginning
at `MP_ACT + 128*M`. It then visits four 16-element activation slices. For
each slice it loads and decodes the packed weights into v00–v15 once, visits
all M activations and accumulates each into that position's partial, then
proceeds to the next weight slice. After all four slices, the correction is
applied separately to each position and the two output planes are updated.

The correction runs after the decoded weight registers are dead. Its writes to
v01, v02, v08 and v09 therefore cannot change the next dot's decoded weights.
No decoded vector is spilled. The candidate follows the existing signed
INT4 nibble extraction, 48-bit dot accumulation, slice order, VCC/VCO reset,
per-K-group sum and scale lookup, `D -= 8*sum(X)` correction, signed floor
scale, and output low/high plane update order.

The named ACT tail needs 32 bytes at M=2 and 96 bytes at M=4; both fit. At M=8,
M*128 activation bytes occupy the full ACT reservation and 32*(M−1)=224 more
bytes are required. The complete layout has only 64 bytes in its named gap,
and those bytes are not a contiguous ACT-tail allocation. The candidate
overlay therefore dispatches M=1 and M=8 through its A fallback. It does not
attempt M=8 reuse or borrow trace, constants, output or metadata bytes.

The data allocation remains the existing 4 KiB RSP DMEM image. Candidate
scratch is 32*(M−1) bytes beyond existing allocations: 32 B at M=2 and 96 B
at M=4. The high-water mark in ACT is 288 B at M=2 and 608 B at M=4. M=8's
224 B request is rejected by the layout check and uses baseline A.

## HOST equivalence contract

`test_decoded_reuse.py` mirrors the changed loop order: decode one 32×64
weight group, visit all positions, preserve each partial, and apply the same
int64 signed-floor correction. It compares every output element to a direct
position-major int64 oracle and verifies the existing fixture/bank digests for
M=1,2,4,8. This validates the schedule's integer algebra. It does not execute
the assembled RSP kernel. The integrated ROM separately runs both overlays
and the guest's existing oracle on the same fixture and records each element
digest for the Lead's future PHYS check.

### Instruction-block equivalence argument

| Block | Baseline A | Reuse R | Equivalence condition |
|---|---|---|---|
| Decode | Unpacks each position's four weight slices into v00–v15. | Unpacks one slice into the same registers, then visits all M positions before decoding the next slice. | Packed source address, nibble sign/offset operations, vector lane order and VCC/VCO resets are unchanged. Each decoded slice remains live through all M consumers and is not overwritten by the dot path. |
| Dot and partial update | Computes each position's slice dot product and adds to that position's 32-byte partial. | Computes the same dot product with the same activation slice and accumulator, then selects that position's partial buffer. | The four slices are added in their original order for each position. `MP_DOT` represents position zero; position p>0 uses `MP_ACT + 128*M + 32*(p-1)`. This scratch does not overlap any position's activation bytes for M=2 or M=4. |
| Correction | After the four slices, subtracts `8*sum(X)` from the position's dot, applies the per-row scale with signed floor division, then updates output low/high planes. | Runs the same correction once per position after its four slices; no decoded weight remains live at this point. | Accumulation width, scale lookup, signed rounding, saturation checks and plane update sequence are retained. The delayed correction reads the same activation and metadata and writes the same position output. |
| Register clobber | Correction uses v01/v02/v08/v09 after decode/dot. | Correction is deferred until all positions have consumed each decoded slice. | Those four registers are dead before correction, and the next decode initializes the full v00–v15 working set. |
| Dispatch and fallback | A handles each supported M. | R is opt-in for M=2/M=4; M=1/M=8 call the unchanged A path. | No M=8 scratch is allocated. M=8 requires 224 B while only 64 B is free in the full 4 KiB map; the 64 B gap is not a contiguous extension of ACT. |

This is a written schedule argument, not an RSP execution result: host schedule
tests do not prove instruction encoding, vector hazards or hardware bit identity.

## Simulation limitations

The two `codesign/pipeline/rsp.py` projections (`conservative_v1` and
`ares_registers_v1`) are **ANALYTIC** issue estimates. They do not validate
retail RSP timing, PI/SP DMA service, DMEM port contention, observer work or
the nominal Count-clock conversion. The prior SCO-211 scoring contradicted
several pipeline rule families. No timing claim follows from either estimate.

**UNCLEAN residuals:** fixtures do not prove all possible inputs; the host
schedule mirror does not test RSP encodings or execution; emulator behavior is
not hardware behavior; no console timing or bit-exact claim exists; the RSP
issue model is uncalibrated; no independent Tensor64 reviewer; no clean-data
claim.
