# Two-step word scan

Rank every row from its top two bits, then score the best 128 rows in full. Weights are unchanged. For any table of signed bytes with one scale per 32 columns (GGUF Q8_0).

| Pass | Program | Bytes a row | RSP time, 260M (512 columns) |
|---|---|---:|---:|
| First, all rows | `kernel.py` | 144 | 345.3 us per 256 rows; 43 ms for 32,000 |
| Second, 128 rows | `rescore.py` | 544 | 733.9 us |
| Last, CPU | rows within `two_step_margin` of the best, in float | | 1.5 rows on average, 14 at most |

Times are from the event emulator (rules `console-3b`), bus idle. Console (probe 4): 350.2 us for the first pass's 256 rows and 737.9 us for the second pass. Other first-pass times per 256 rows: 64 columns 57.0 us, 384 columns 267.8, 768 columns 526.4, 1,024 columns 713.2. All output words matched the numpy model at each width.

**Chosen words.** On 260M's own table and final states, the two passes and the float check gave the full scan's word in all 9,176 states tried: 1,176 from the 12 console prompts with greedy replies, 8,000 from replies sampled at temperature 1. This is a test, not a proof: the first pass has no bound. On all 20,437 sampled states a float model of the first pass with the stored scales left 3 best words outside the first 64 rows and 1 outside the first 128. The second pass and the float check are exact among the 128 rows, because `margin` covers every rounding step; the largest error seen was 15% of it.

**Files.** `modulo.py` schedules a loop with overlapping turns and assigns registers, with CP-SAT. Both loops are proven shortest in total length for their period. The first pass is at its floor (73 vector instructions in 74 cycles). The second has a period of 18; 16 and 17 are proven impossible with two overlapping turns. `two_step.c` is the CPU side.

**Use.** Cartridge: first-pass packets 4.6 MB and full rows 17.4 MB. Launches of 256 rows are 36,864 B (72 sectors). Write the first `two_step_first` bytes to data memory once a word, then four command words a launch: packet, output, blocks, threshold. Output is 512 B of scores and 32 B of flags.

**Limits.** First pass 64 to 1,024 columns in whole tiles; second pass up to 768. Exact whole-number scales need a table whose scales span five powers of two or fewer (`rescore.whole` returns None otherwise).

Check: `uv run --no-project --with ortools --with numpy python -B kernel.py 512`, the same for `rescore.py`, and `test_two_step.py`. Real-table check: `work/kernel-library/two-step/whole.py`.

— t64-kernels (Opus 5.6, low)
