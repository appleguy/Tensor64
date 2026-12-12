# Paired L1 attention on the RSP

This is a full-context two-head microbenchmark. It consumes distinct queries and a single 128 by 64 K and V plane. It makes no change to the trained attention graph, the repeated reads or the lifetime of any history. Run on stock RI with the E3fix 5/3/15/0 cartridge profile. The runner checks the installed firmware and restores the demo. Emulator output is used for correctness only.

## Arithmetic

Each vector holds eight positions for QK or eight dimensions for AV. LPV places eight signed bytes in the high bits. VMACF multiplies by the signed 16-bit query or the nonnegative coefficient and doubles the product. VMUDL on a zero vector initializes the accumulator without a rounding bias. Every intermediate sum fits in 48 bits, including the synthetic −128 tests. VSAR supplies the three 16-bit limbs. Multiplication by 128 with a 16-bit shift recovers the exact dot product. Only the low two limbs of the resulting accumulator are stored. Saturated destinations are ignored.

The CPU converts positive, normal half scales, computes the stable softmax and scales the integer result. The accelerated arm uses the existing x5v6 softmax helper and folds the power-of-two head scale into the FP32 query scale. Exact output is checked on every row. The retained decoder oracle uses all original division operations. This finite check does not establish universal equivalence of the accelerated helper.

## Service ledger

| Operation | Input | Matrix | Output | Command | Transfers |
| --- | ---: | ---: | ---: | ---: | ---: |
| QK | 256 | 8,192 | 1,024 | 32 | 19 |
| AV | 512 | 8,192 | 512 | 32 | 11 |

Transfers count the SP command DMA. An independent sweep repeats only the matrix transfer per head in the same invocation. Paired storage occupies 512 bytes for the operands, 2,048 for the ping/pong tiles, 1,024 for outputs and 32 for the command. Highest used byte is 0xf1f. One transfer runs ahead. The RSP uses the same tile for both queries before it can be overwritten. K uses [16,64,8]. Blocked V uses [8,128,8]. Linear V uses [128,64] and skips 56 bytes after each eight-byte read. The skip field counts bytes per row. Matrix DMA byte counts agree between both paired layouts. The two layouts coexist only in the benchmark.

Modes 0 and 5 use independent sweeps with blocked values. Modes 1 and 3 pair both heads with blocked values. Modes 2 and 4 pair both heads with strided reads of linear values. Modes 3–7 use the accelerated softmax. Modes 6 and 7 repeat modes 3 and 4 with one competing 16,512-byte cart read. That transfer starts before QK and must complete before return. Cold scale reads, SP launch, score conversion, coefficient publication and output scaling enter the timer. Fixture construction, KV append, overlay replacement, comparison and reporting are outside. Do not add a separate command DMA cost to observed wall time.

## Reproduce

1. Capture the paired inputs using `export/l1-fixed-20261211/l1-gqa-capture-20261212.py` under the L1 co-design workspace. Use the verified 3B V3 cart and pinned input windows. Twelve real pairs cover two rows and six read sites. The host checks batch against incremental results at the last query.
2. Run `python3 generate.py <capture.jsonl> <fresh-directory>` in the host trainer environment. It adds four limit cases. The cross build needs gqa.bin and fixture.h in the build root. The Mac Pro wrapper `console/l1-gqa-20261212/l1-compile-gqa-20261212.py` sends the pinned sources and these two generated inputs.
3. Run `python3 score_gqa.py functional.log l1_gqa_probe.z64` on the Ares log. Supply that directory as `T64_GQA_EMU` to pytest for transcript fault tests. The paired console runner accepts a previously checked image through `scripts/run_l1_panel_physical.py`. Its existing lock, hold, device identity, firmware comparison and restore requirements apply.
4. The two-run PHYS replay uses `console/l1-verify-physical-20261212.py gqe1 gqe2`, then `console/l1-gqa-deltas-20261212.py gqe1 gqe2`. Real decoder inputs alone determine the service comparisons. Scaling by 84 illustrates a serialized step and does not price the whole model.

## Append extension

A ROM containing the GQAX write format must also emit 20 ordered WRITE
records. Each trial updates four heads with cold destination histories.
Even, odd, full, and wrapped sweeps check the untouched bytes independently.
Host reconstruction covers a 67,712-byte image per trial. The ROM hashes
the uncached view after publication, including both guards per head.
This is an aggregate FNV witness, with the corresponding collision risk.

All modes publish each 16-byte K line after two byte stores except mode 4,
which uses a range writeback and invalidate. K is [16,64,8]. V is [8,128,8]
in modes 0, 3 and 4 and [128,64] in 1 and 2. Mode 0 uses cached LD/SD
with line writeback and invalidate. Mode 3 uses the uncached alias after
an initial writeback and invalidate. It requires exclusive ownership
through the final visibility fence. Mode 2 loads both halves before
Create Dirty Exclusive and replaces a whole aligned 16-byte line.
Issuing that operation on a partial V tile would corrupt its neighbour.

Write records time the K, V and paired half-scale stores of already
quantized inputs. They exclude rotation, quantization and cache preparation.
Scale the per-position service by 18 append sites, while the three
extra rereads raise the number of two-query read calls to 84. Boot and PI
checks are unchanged. The host scorer still accepts earlier read-only ROMs.

## Four-pair chain extension

A ROM embedding GQAX,CHAIN performs 144 additional ordered group checks.
Each group combines four captured pairs or four stress pairs, with independent
data, interleaved scales and 2,832 bytes of aligned work per KV head. These
are concurrent service fixtures. They do not represent a single learned site.
The CPU writes back and invalidates the complete scratch allocation before
timing. It touches an SP output only after HALT and the DMEM completion word.
Coefficients are published before the corresponding AV operation. DMEM
0xf00..0xf3f accommodates no more than two descriptors and the combined
path launches six times for the same eight arithmetic operations.

| Host stage | SP commands in the combined path | Concurrent CPU work |
| --- | --- | --- |
| 0 | K0 | Wait for first result |
| 1 | K1, K2 | Bridge 0 |
| 2 | K3, V0 | Bridge 1 |
| 3 | V1 | Bridge 2 |
| 4 | V2 | Bridge 3 |
| 5 | V3 | Finalize 0 through 2 |
| Tail | Idle | Finalize 3 |

Modes 0/3 are serialized. Modes 1/4 dispatch eight individual commands
while overlapping CPU work. Modes 2/5 use the table above. Modes 3–5
issue one concurrent 66,048-byte PI transfer with poisoned destination,
readback and drain. No slow bus profile is allowed. Compare within a ROM
on identical inputs. Neither timing nor code layout transfers automatically
between builds. The test scores every intermediate and all output bytes.

## Live lengths

The LIVE panel covers every nonempty prefix of a 128-row bank. It keeps the
captured Q fixed. This isolates device arithmetic, so no score here estimates
the quality of a short prompt. Each group compares four paths in rotating
order. Arms 0/2 bound just the CPU bridge to L live rows. Arms 1/3 also
shorten both RSP dots and DMA. Arms 2/3 request the same 66,048 PI bytes as
the contended full-length control. All use the six-launch schedule above.
Use the no-PI totals and the contended totals separately, including the
final drain. Always compare full-length timing against the CHAIN emitted
by the same image.

For paired blocked descriptors only, word 6 can request L = 1..128. Zero
keeps the fixed path. The CPU owns this field until dispatch. On final
completion RSP reuses it in the first command as the DONE word. Let T be
ceil(L/8). One QK pair moves 32+256+512T+64T bytes. Computed tiles are
contiguous in DMEM with head stride 32T. The final two-row write skips
512-32T bytes **in RDRAM only**. Each V pair moves 32+512+64L+512 bytes.
It reads 8L bytes at each 1024-byte pitch and executes 8T MACs per
feature. LPV lookahead stays within the owned tile, and all final lanes
beyond L multiply zero coefficients. In both cases the numbers include
the 32-byte descriptor. IMEM overlays and postprocessing are separate.

The unused K, V and half-scale rows are poisoned. At each length the ROM
checks every live QK term, every AV sum against a CPU dot, coefficient
padding and the untouched QK output suffix beyond whole tiles. The host
also checks the ordered digests of all coefficient vectors, scales and
FP32 outputs against `generate.live_pin`. Group 3 includes adversarial
cases. Treat them separately from captured timing.

## Within-image CPU bridge test

BRIDGE rotates through eight arms for each of four query groups and
eight sweeps. Bit 0 expands K and V scales two rows at a time. One LD
brings four big-endian positive, normal FP16 values into a 64-bit GPR.
After DSRL/masks, two DSLL and two DADDU insert the FP32 exponent bias
without a carry into the other lane. Two aligned SD publish contiguous
scales to CPU-private scratch. This transform requires the decoder's
minimum-normal scale floor and its zero-vector scale of 1. It is not
a general half conversion.

Bit 1 uses interleaved single-precision exponent chains. The dependent
Horner steps for one position are separated by independent operations
for its neighbour while the sum stays ordered. Both the rounding order
and the -86 cutoff are unchanged. Avoid consecutive MUL instructions,
even across compiler boundaries. See the [NEC manual, pp. 232–233](https://n64dev.org/p/U10504EJ7V0UMJ1.pdf#page=232)
for FPU synchronization and the [LLVM workaround](https://www.llvm.org/doxygen/MipsMulMulBugPass_8cpp_source.html)
for affected VR4300 revisions.

Bit 2 enables the same 66,048-byte PI load. Every arm uses the six-launch
RSP schedule and fixed-length DMA. LIVE exercises both CPU changes
together, including the odd-length case. CHAIN remains the scalar control.
The comparison is with the same ROM and sweep. Results from a shifted
code or data layout need new timing.
