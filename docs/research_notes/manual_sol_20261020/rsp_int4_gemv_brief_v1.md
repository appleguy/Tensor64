# Brief: beat our N64 RSP INT4 GEMV kernel (manual GPT-6 Sol run, 2026-10-20)

You are writing RSP microcode for a real, physical Nintendo 64 that runs a small language model. Your kernel will be
assembled, checked bit-exactly against a host oracle, and timed on the physical console. Your numeric predictions
are recorded before we run anything and scored afterwards. Attached: `rsp_gemv_pipeline_cached_wait.S`, the kernel you
are trying to beat (libdragon rspq overlay syntax).

## What the kernel computes (fixed contract; must stay bit-exact)

GEMV `out[r] = sum over groups g of floor(D[r,g] * S[t] / 512)`, where `D[r,g] = sum_{j<64} w[r, 64g+j] * act[64g+j]`.

- Weights `w`: signed INT4, values -8..7, stored as unsigned nibbles `n = w + 8`. 4 bits per weight on the medium.
- Scales `S`: unsigned Q0.15, 1 <= S <= 32767, one per tile of 8 rows x 64 columns: `t = g*(rows/8) + r/8`.
- Activations `act`: int16 storage, values clamped to -8191..8191 (14-bit signed). `sums[g] = sum_{j<64} act[64g+j]`
  (int32) is supplied, so `D = sum(n*act) - 8*sums[g]` is available if you want unsigned nibbles.
- `floor` is toward minus infinity (C reference: `prod >= 0 ? prod/512 : -((-prod+511)/512)` on int64 `D*S`).
- The output is signed int32 (Q6), summed exactly over groups; the host rejects overflow, so you may assume it fits.
- Shapes: rows % 32 == 0, cols % 64 == 0. Decode-time shapes: 512x512, 128x512, 1024x512, 512x1024 (FFN down),
  128x512 + 8192x128 (low-rank LM head). |D| <= 64*8*8191 < 2^22.

C reference (ours, canonical layout):

```c
int code(const uint8_t *codes, unsigned rows, unsigned r, unsigned c) {      /* returns w in -8..7 */
    size_t t = (size_t)(c / 64) * (rows / 8) + r / 8;
    size_t p = t * 256 + ((c % 64) / 4) * 16 + (r % 8) * 2;                  /* 256 B per 8x64 tile */
    unsigned word = ((unsigned)codes[p] << 8) | codes[p + 1];                 /* big-endian halfword */
    return (int)((word >> (4 * (c % 4))) & 15u) - 8;  }                       /* lane = row, 4 cols/halfword */
unsigned scale_q15(const uint8_t *scales, unsigned rows, unsigned r, unsigned g) {
    size_t t = (size_t)g * (rows / 8) + r / 8; return ((unsigned)scales[2*t] << 8) | scales[2*t + 1]; }
```

**What you may change:** the on-medium weight/scale layout (we repack offline; give us the repack function), the DMEM
layout, the inner-loop structure, and the command arguments (give the C adapter change). **What you may not change:**
4 bits per weight on the medium (plus at most the current scale overhead), the arithmetic contract above, exactness on
every legal input, the libdragon rspq overlay model (other overlays share the RSP), the CPU decoder outside the adapter.

## Measured facts (physical console, ours)

- The attached kernel: 120.7 MMAC/s body GEMV, 121.9 MMAC/s LM head (SOL5, 2026-10-15). Peak for one 8-lane MAC per
  RSP cycle at 62.5 MHz is 500 MMAC/s, so we run ~24% of that peak. Its inner loop unpacks nibbles with vand plus
  multiply-shifts (see `unpack_4words`) and reconstructs the exact 48-bit `2*D*S` with VMULF/VMACF + two VMADH.
- GEMV is the largest decode stage: 10,166,460 CP0 ticks (46.875 MHz) = 216.9 ms of a 492.6 ms decoded token in our
  current decoder (control case of a 2026-10-20 run). Everything else (norm, softmax, RoPE, KV, PI streaming waits) is
  the rest. A 2x faster GEMV would save ~108 ms per token.
- Weights for the FFN are streamed from cartridge SDRAM over PI into RDRAM ahead of use; the RSP reads them from RDRAM by
  SP DMA. The kernel already double-buffers 1 KiB weight blocks in DMEM (GV_W0/GV_W1).

## What to deliver

1. The kernel: a complete rspq overlay `.S` (libdragon syntax, same assembler conventions as the attachment), with every
   hazard you rely on cited to a primary source (SGI/Nintendo RSP Programmer's Guide page, or libdragon source/line).
2. If you change the layout: a C function that repacks our canonical codes/scales into yours, and the adapter change.
3. A host C model of your microcode arithmetic (lane-by-lane, including accumulator behavior and clamping), plus tests
   that we can compile with `cc`: exhaustive w in -8..7 x act at {-8191,-8190,-1,0,1,8190,8191} x S boundaries, random
   shapes for every shape above, and a check against the C reference. Say which RSP behaviors your model assumes.
4. A cycle-by-cycle schedule of the steady-state inner loop: SU/VU dual issue, load-use and VU result latencies, DMA
   overlap. From it, **predict MMAC/s for 512x512, 1024x512, 512x1024 and 8192x128**, with a +/- range. These numbers
   are pre-registered: we compare them with the console.
5. The 3 riskiest assumptions, and how to test each one on hardware cheaply.

If you cannot assemble or run code in your environment, say so and deliver source plus reasoning; we assemble and run.
Label every claim MEASURED (you ran it), REPORTED (a cited source says so) or ANALYTIC (your derivation).
