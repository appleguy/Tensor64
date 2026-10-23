# WP3a review (t64-codesign, 2026-10-23 13:3x PDT; worker: Codex Luna high, commit 0ec9e469)

Verdict: reproducible and mostly sound; two real findings and one gap. Nothing here needs a console run.

| Check | Result | Evidence |
|---|---|---|
| Regeneration | PASS | `go run gen_inventory.go fv3_r1_attention.objdump.txt` gives inventory.json SHA-256 ffc07dbc...c8fdb9 (identical); objdump SHA 276cf679... matches the recorded value |
| Instruction counts | PASS | independent recount, 44/44 blocks, 0 mismatches, 0 overlaps, 248 instructions covered |
| Static FPU op counts vs table | PASS | blocks hold mul.s 14, add.s 8, sub.s 2, div.s 3, cvt.s.w 2: equals the table's 3+10+1, 7+1, 2, 1+1+1, 1+1 |
| Table arithmetic | PASS | rows 26+104+4+37+31=202; 20,480 x 202 + 160 x 31 = 4,141,920 cycles = 44.18048 ms at 93.75 MHz; 82.043 - 44.18048 = 37.86252; ratio 53.85% |
| Trip counts | PASS (scenario) | 20 calls/token = 5 groups x 2 layers x 2 loops; 8 heads x 128 ctx = 20,480 rows; the n=128 ceiling is stated as a scenario, actual n for token 3 stays UNKNOWN |
| Page citations (NEC manual 7.5.6 pp. 230-233, 4.6.5 p. 109) | NOT VERIFIED | the manual text is not in /Volumes/NVM/n64-research (only source notes); the one PDF copy is in a restricted leak archive that I did not open. Values ADD.S/SUB.S 3, MUL.S 5, DIV.S 29, C.cond 1 match my knowledge; CVT.S.W 5 and the "+1 dependent-result" rule are unconfirmed |

## Finding 1: the table counts one compare too many (0.5%)
Row "Convert dot and score scale" says `2 x C.cond.S`; the score loop (0x8001d698..0x8001d6e0) has exactly ONE compare, `c.lt.s` at 0x8001d6c4. The other four compares sit at 0x8001d704, 0x8001d714 (exp, the table's 2), 0x8001d80c (normalize, 1) and 0x8001d834 (per head, 1), so in-scope static `c.lt.s` = 5 while the table implies 6. Corrected row = 25 PClocks, row subtotal 201, total 20,480 x 201 + 160 x 31 = 4,121,440 cycles = 43.96203 ms (53.58% of 82.043). The conclusion (about half unexplained) is unchanged.

## Finding 2: scope statement is wider than the 44 blocks
`inventory.json` scope says it includes "stage entry/setup" and "stage-end hook, end clock read and tick update", yet 344 of the 592 objdump instructions are in no block and are not listed as excluded: 0x8001d000..0x8001d378 (223: prologue, callee-saved FP spills ldc1/sdc1, `c.ult.s`, `c.lt.s`, `mul.s`, `cvt.s.w`, 10 `jalr`), 0x8001d448..0x8001d5a8 (89: gp-relative hook pointer test then `jalr`, a 64-bit counter loop with a back edge at 0x8001d5a4, i.e. the instrumentation/tick update), 0x8001d8c0..0x8001d93c (32: exit and cold branches back into 0x8001d448..). These run a bounded number of times per call; if they ran once per call they would add at most about 344 cycles x 20 = 6,880 cycles (0.07 ms) apart from the hook callees' cost (UNKNOWN, already a named U term). Fix: add an `excluded_ranges` list with reason and observed-once-per-call status; do not claim "stage entry/setup" is in scope.

## Gap: loop attribution of the 0x8001d4e4 back edge
`beqz s1, 0x8001d4e4` at 0x8001d5a4 and 0x8001d8cc loops through the instrumentation region; its trip count (per head? per call?) is not stated. It matters only if per head (160 x region).

## Note
Someone else has an uncommitted, more careful rewording of the 53.85% paragraph in ideal_cycles.md (same file); I did not touch it. Scratch: /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/wp3a_review/scope/main.go (reruns the scope map).
