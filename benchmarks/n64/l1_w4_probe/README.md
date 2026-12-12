# L1 scaled W4 projection panel

Test the complete 512 × 512 recurrent query projection with an independent scalar label for every signed Q6 output. The kernel uses the in-place masked byte technique from [the W4 format study](../../../docs/research_notes/2026-11-17_rsp_lowbit_formats.md). It adds a full-precision residual path, unsigned per-tile scaling, accumulation with floor per group, strided inputs repacked at export, overlapped SP DMA, CPU dequantization and a measured PI window. The panel does not execute an entire recurrent pass.

## Arithmetic

Each byte B stores two offset-binary weights, low nibble u and high nibble v. LUV gives V = 128B and VAND gives H = V & 0x7800 = 2048v. Write the activation pair as x and y = 16q + r with 0 ≤ r < 16. The high 32 accumulator bits receive

    V*x + H*(q-x) + H*(4096*r)/65536 = 128*(u*x + v*y).

Use VMUDH on the first V*x, VMADH for subsequent high terms and signed by unsigned VMADM for the remainder. The remainder product has 23 zero low bits, so changes to the low accumulator from VAND cannot carry into the dot. Intermediate high sums wrap in 32 bits. The complete unsigned dot is bounded by 64 × 15 × 8192 × 128 below signed int32. After subtracting the precomputed 1024 × sum of effective activations for each group the signed dot D is in units of 128. The product of D times 128 is bounded by 64 × 8 × 8192 × 128.

Each group contributes floor(D × S / 512), where S is the unsigned Q15 scale shifted by exponent 0 or 1. VMUDL of the low half times S and VMADM of the signed high half times S give the exact result. Keep the full decoder's signed intermediate bound. Partial sums outside the signed range are unsupported. The scalar labels check it. The fast path rounds each odd input code to 16 with ties to even. It omits 32 VMADM per tile. It is a separate numerical contract with its own labels and evaluation.

## Layout and timing

- A record contains four 8 × 64 tiles and four 16-bit scales. 128 × 1,032 = 132,096 bytes. Reorder offline from the canonical export without a size change. Stage 1,568 bytes of transformed activations and biases in DMEM. Read into alternating banks and emit one 128-byte planar stripe after each set of eight groups.
- One projection reads 132,096 weight bytes and 1,568 activation bytes via SP DMA. It writes 2,048 bytes of signed Q6 scores. Count the 32-byte argument upload separately. The host computes FP32 outputs from the 16 published stripes in the overlapped modes.
- Kernel mode excludes activation packing and the FP32 consumer. Its active timer includes command start, polling and output DMA. Resident mode adds timed preparation and CPU output conversion. Short and long also prefetch 16,512 or 74,304 separate cart bytes and drain both engines. CPU last uses the short transfer and moves conversion behind the RSP. PI last defers that transfer until after compute. The prefetch buffer is overwritten and verified each trial. A future projection would have to use that prefetch for the traffic to be productive. Cache preparation, asset checks, PI register setup and restoration, USB and label comparisons are outside the clock.
- Use E3fix with PI 5/3/15/0, stock RI. Test unmodified `make all` for seeded synthetic inputs or pass `SOURCE_FIXTURE` for a private canonical input. In either case keep outputs and weights outside Git. Cross-build on the Mac Pro. Use the adjacent aggressive core Ares runner with `--protocol w4` then `score_l1w4.py` to check guest function. Ares supplies no physical speed evidence. The console runner also verifies identity, firmware, ROM and restoration under the hardware lock.
- Six schedules × three trials × eight inputs × two arithmetic modes give 288 measurements and 147,456 signed output comparisons per full capture. Use physical medians and report the full timer boundary. Distinguish this projection from adapter tails, attention, expert routing, sparse storage and end-to-end decode.
