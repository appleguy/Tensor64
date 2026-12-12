# L1 scaled W4 projection panel

Test the complete 512 × 512 recurrent query projection with an independent scalar label for every signed Q6 output. The kernel uses the in-place masked byte technique from [the W4 format study](../../../docs/research_notes/2026-11-17_rsp_lowbit_formats.md). It adds a full-precision residual path, unsigned per-tile scaling, accumulation with floor per group, strided inputs repacked at export, overlapped SP DMA, CPU dequantization and a measured PI window. The panel does not execute an entire recurrent pass.

## Arithmetic

Each byte B stores two offset-binary weights, low nibble u and high nibble v. LUV gives V = 128B and VAND gives H = V & 0x7800 = 2048v. Write the activation pair as x and y = 16q + r with 0 ≤ r < 16. The high 32 accumulator bits receive

    V*x + H*(q-x) + H*(4096*r)/65536 = 128*(u*x + v*y).

Start with a signed correction. Write −sum(x+y) = 16h + l over the 32 pairs. Seed ACC[47:16] with 16,384h + 1,024l using VMUDH and VMADH. Both coefficients fit signed lanes, even if all odd inputs round to ±8,192. Use VMADH for V*x and H*(q-x) and signed by unsigned VMADM for the remainder. The latter product has 23 zero low bits. Replacing ACC[15:0] with VAND or VADD cannot change a carry into the dot. Intermediate high sums wrap in 32 bits. The complete signed result is 128D with absolute value bounded by 64 × 8 × 8,192 × 128.

The last four LUVs of each tile stage the next four pairs. Addressing wraps within that same 1,024-byte weight area at tile four. Two high masks fit between the extraction of the signed dot and the scale product. The next seed fits between extraction and add of that scale product. The next tile stores the current two output vectors. The first store goes to an unused 32-byte discard slot, and the final store drains explicitly. This pipelining keeps each mode in one shared microcode image.

Each group contributes floor(D × S / 512), where S is the unsigned Q15 scale shifted by exponent 0 or 1. VMUDL of the low half times S and VMADM of the signed high half times S give the exact result. Keep the full decoder's signed intermediate bound. Partial sums outside the signed range are unsupported. The scalar labels check it. The fast path rounds each odd input code to 16 with ties to even. It omits 32 VMADM per tile. It is a separate numerical contract with its own labels and evaluation.

## Layout and timing

- A record contains four 8 × 64 tiles and four 16-bit scales. 128 × 1,032 = 132,096 bytes. Reorder offline from the canonical export without a size change. Stage 1,568 bytes of transformed activations and biases in DMEM. Read into alternating banks and emit one 128-byte planar stripe after each set of eight groups.
- One projection reads 132,096 weight bytes and 1,568 activation bytes via SP DMA. It writes 2,048 bytes of signed Q6 scores. Count the 32-byte argument upload separately. The CPU converts the 16 published stripes using the fixture’s fixed factor. Inputs start as signed int16 activation codes. End-to-end cost must add activation extrema, scaling and FP32 to integer conversion.
- Kernel mode excludes activation packing and the FP32 consumer. Its active timer includes command start, polling and output DMA. Resident mode adds timed preparation and CPU output conversion. Short and long also prefetch 16,512 or 74,304 separate cart bytes and drain both engines. CPU last uses the short transfer and moves conversion behind the RSP. PI last defers that transfer until after compute. The prefetch buffer is overwritten and verified each trial. A future projection would have to use that prefetch for the traffic to be productive. Cache preparation, asset checks, PI register setup and restoration, USB and label comparisons are outside the clock.
- Use E3fix with PI 5/3/15/0, stock RI. Test unmodified `make all` for seeded synthetic inputs or pass `SOURCE_FIXTURE` for a private canonical input. In either case keep outputs and weights outside Git. Cross-build on the Mac Pro. Use the adjacent aggressive core Ares runner with `--protocol w4` then `score_l1w4.py` to check guest function. Ares supplies no physical speed evidence. The console runner also verifies identity, firmware, ROM and restoration under the hardware lock.
- Six schedules × three trials × eight inputs × two arithmetic modes give 288 measurements and 147,456 signed output comparisons per full capture. Use physical medians and report the full timer boundary. Distinguish this projection from adapter tails, attention, expert routing, sparse storage and end-to-end decode.

## Protocol versions

The ROM, START and DONE lines must agree. Both versions verify all 512 output words after each run. Keep the input SHA, panel checksum, ROM and firmware evidence alongside the raw capture.

- V1 uses quantized activations. Modes 4 and 5 defer the CPU reduction and the PI request respectively.
- V2 appends 4,096 big-endian FP32 inputs and eight FP32 output factors to the independently checked 173,057-byte integer fixture. The generator verifies all rounded codes and factors. The timed path now finds max magnitude, converts activations and scales the output. Modes 2 and 3 issue the 16,512 and 74,304 byte copies after activation packing. Modes 4 and 5 issue the same copies before packing. These are synthetic prefetches to a separate buffer.
- Compare matching arithmetic, fixture and clock boundaries. `active` covers the in-flight RSP path. `total` also charges exposed work and the terminal PI wait. Do not sum overlapping durations. Mode 0 is a kernel control. Mode 1 represents a resident matrix without PI. Fold16 changes the low bits of the odd input and requires its own model-quality evaluation.

Run `python -m pytest benchmarks/n64/l1_w4_probe/test_l1w4.py` from the source root. These fixtures do not require trained weights or hardware. Never infer a console rate from the synthetic or emulator clocks.

## V3 CPU comparison

Build with `T64_W4_CPU=1` and an FP32 fixture. V3 rotates control, Create Dirty Exclusive (CDE) and 64-bit CPU arithmetic by `(trial + mode + id) % 3` inside one ROM. Compare within the same boot, schedule, arithmetic and input. There are eight observations per variant per cell. The host scorer rejects mismatched signatures and separates variants. The RSP object, transfer lengths and PI profile are fixed.

- CDE uses CACHE 0x0D only on dedicated cached lines fully overwritten by the CPU. It covers 128 bytes of pairs per group, 64 bytes of residues only when used, and 128 output bytes per stripe. Bias, RSP output halves, PI destination and command words are excluded. Existing writeback and invalidation boundaries still apply. Do not introduce reads or another owner before full-line initialization.
- The wide path uses two independent 31-bit nonnegative magnitudes per 64-bit register. The sentinel prevents lane borrows. Two 64-bit loads then reassemble four signed output words from big-endian halves in each output iteration. Never infer speed from instruction count. The output step can overlap the next stripe.
- The control executes the ordinary FP32 conversion path in the same binary. Binary layout and interrupt variance remain reasons to repeat on more than one boot.

## V4 QKV joint projection

For an FP32 input with T64_W4_CPU=1, concatenate two 189,473-byte fixtures in Q then K/V order. The generator checks that both the input codes and raw float values match. It keeps every trained coefficient and exponent in the original projection. The 1,024 outputs cover Q512, K256 and V256 from **one** attention visit. No cache slot, layer or token shares a learned projection.

Rotate three variants with the same index rule as V3. All use ordinary peak detection, full-line CDE preparation and a 64-bit output join. Separate prepares the activation three times with 16/8/8 stripes across three launches. Reuse computes it once with the same three launches. Fused prepares once and dispatches 32 contiguous stripes in one launch. The kernel control precomputes the input outside the timer. In all cases keep every output and compare every word.

For 524,288 MACs each path reads 256 × 1,032 weight bytes and writes 32 × 128 bytes. Each launch adds 1,568 activation bytes and a 32-byte command, giving 273,088 bytes for separate or reuse and 269,888 for fused. A pinned contiguous layout gives the fused path zero incremental PI traffic. Streaming a partial group requires a different availability check. Neither packing time nor active time can be added to the wall time. Active includes the tail of the overlapped output consumer. A long outstanding PI transfer can hide the entire benefit.

## Expert pair streaming and fault isolation

Build with a private six-record FP32 input (6 × 189,473 bytes), `T64_W4_CPU=1` and the normal E3fix profile. Order is gate and up for expert 0, gate and up for expert 1, then their respective down projections. Every matrix has its own eight recorded operands, exact and folded oracle. The runner streams 792,576 bytes per measurement. Down consumes recorded input, so this omits activation, route and mixture. Every measurement compares all 3,072 integer and FP32 outputs against the oracle. Weight transfer begins before the first conversion. Active spans include polling, DMA and CPU conversion. Wait counts only the exposed producer stalls observed at the head. It cannot measure all PI busy time. SP status must be halted and the shared publish count must finish at the last fragment's stripe count.

* V5 sweeps 56 or 64 tiles with three buffers, then 72, 80, 88 or 96 with two. Each tile record is 1,032 bytes. Every eight records form a stripe of 32 output rows.
* V6 adds `T64_W4_SPLIT=1`. Compare 56 with two and three buffers. Compare 96+32 with 96+24+8 on the last or every projection and 64+48+16 on each. Ring reuse waits for the consumer to halt. All plans read the same bytes. A V6 console mismatch on 64+48+16 blocks promotion, including any claim that PI transfers at this rate are always clean.
* V7 also sets `T64_W4_DIAG=1`. Nine trials check the live destination after each consumption before any reuse. Upon an error, drain PI, restore profile and report the first differing byte offsets against the boot copy and its FNV, then the result after replaying both inputs with unchanged activations. Emits an error even if both replays recover. Verification changes the timing. Ignore V7 throughput.

* V8 sets `T64_W4_GUARD=1` with split enabled. Each command starts or carries an eight-lane byte check in DMEM 0xee0. For each 1,032-byte tile, XOR its eight scale bytes, then alternately add and XOR the 128 code vectors modulo 256, starting with addition. The RSP uses the live LUV data and a separate scale read. The CPU checks against the offline prefix at every fragment end while the SP is halted. On failure the V7 fault capture runs and the command fails. Before timing, one clean and two intentionally corrupted private copies must produce proof mask 7. The integrity check sees every single changed byte it samples, since every subsequent operation is a permutation in that lane. Multiple changes can cancel. It does not cover miscomputed products, bad addresses that alias equal data, or a scale read corrupted only in the arithmetic path.

Two V8 console boots completed 576 pairs and both fault injections per boot at PI 5/3/15/0. Across 48 measurements per cell, 96+32 with a final 96+24+8 (folded) took a median 1,630,902 CPU Count ticks. The V6 failure remains unresolved. A release needs independent integer output checks, production placement for the prefix references and a demonstrated recovery path. The benchmark retains every 32-row boundary for flexibility. A fixed 96+32 profile needs two 8-byte references per 512×512 matrix, or 6,960 bytes for 435 expert matrices. An extra boundary only for down needs another 1,160 bytes.

The probe alone can clear a pre-existing sticky flag once before its very first stream, while PI is idle. It records that initial value. Subsequent faults fail closed. The boot copy is verification scratch, excluded from production layout. The caller checks gateware, profile, post-upload and restoration hashes. A guest failure stays a failure after successful restoration.

## Causal pair with activation and mixture

V9 adds `CHAIN_FIXTURE` to V8. Its inputs are two captured 512-lane operands from the actual shared F128 refinement and two captured normalized mixture coefficients for each of eight cases. These are held fixed for both local arithmetic paths. The console computes all six affine projections. Between up and down the CPU evaluates the binary32 polynomial SwiGLU, packs the live result and passes it to the RSP. It combines the two new down projections before stopping the clock. Timings exclude routing, F128, the shared adapter, residual, reference checks and output hashing. `pack` now includes SwiGLU. `mix_ticks` is inside `ready` and outside `active`. The signed floor, rounded-odd and exact paths retain their original semantics.

The 98,432-byte supplemental fixture contains 16 mixture coefficients, then for each expert 4,096 locally folded SwiGLU outputs, 4,096 signed down-projection results and eight reconstruction factors, then 8,192 mixed outputs. Elements are big-endian binary32 or i32, in that order. The generator independently reconstructs both branches from gate and up and checks all supplied values, including down operands in the base fixture. Never use the original exact down inputs as the folded path. The guest compares every bit of both 512-lane products and each 512-lane mixture. The scorer binds both input hashes, all commands and per-case mixture signatures.
