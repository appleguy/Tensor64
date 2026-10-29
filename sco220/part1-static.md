# SCO-220 part 1 — static Q6 instruction decomposition

**HOST / ANALYTIC / UNCLEAN.** This is source inspection and static counting only. No kernel source or pinned file was changed. No console, GPU, or training data was used.

## Source and shape

**HOST.** Canonical source: `/Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/q6_integrated_probe/rsp_multipos_q6.S`. The comparison source at `benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6.S` is byte-identical, SHA-256 `da5d1078da80c339e2b7e3604e3680e09e0b207d71bdba40de2a74438742f913`; it therefore has the same instruction counts and schedule. The task's full block is 32 output rows by 512 input columns, issued as eight 32×64 Q6 group commands.

**HOST.** For each position and each 32×64 group, `compute_position` visits 4 row groups × 4 column slices. A slice loads four 16-byte packed-weight vectors, decodes them into 16 vector registers, loads two activation vectors and two dot-accumulator vectors, and executes 16 vector multiply-accumulates. Thus there are 16 slices per group, 128 slices per full block, and 2,048 dot MAC instructions per position-block. A position does its own unpack: schedule A transfers one weight group for M positions, but calls `compute_position` separately for each position; schedule S also reloads the group per position. No decoded vector is currently shared across positions.

## Dynamic instruction words per position per 32×512 block

**ANALYTIC.** Counts below expand the two unpack macros and the dot macro, and multiply the row/column loop bodies by their executed trip counts. The 11,120 total includes explicit NOP instructions and branch delay slots, but excludes hardware interlock stalls, taken-branch bubbles, command dispatch, SP DMA service, and CPU observer work.

| Class | Count | How to check |
|---|---:|---|
| Dot vector multiply-accumulate (`VMUDH`/`VMADH`) | 2,048 | 16 per slice × 128 slices |
| Scale/correction vector multiply-accumulate (`VMUDL`/`VMADM`/`VMADN`/`VMADH`) | 128 | 4 per row group × 4 row groups × 8 K groups |
| INT4 unpack: `VMUDL` plus `VAND` | 3,072 | 24 per slice × 128 slices; 1,536 of each opcode |
| Vector loads (`LQV`) | 1,184 | 148 per 32×64 group × 8 groups |
| Vector stores (`SQV`) | 384 | 48 per group × 8 groups |
| Scalar metadata loads (`LHU`/`LW`) | 64 | 2 per row group × 4 × 8 |
| Other scalar address/index/loop ALU instructions | 2,216 | Residual scalar ALU count after the classes above |
| Scalar/vector control transfers (`MTC2`/`CTC2`) | 136 | 128 `MTC2` + 8 `CTC2` |
| Other vector arithmetic (`VSAR`, `VADD[C]`, `VSUB[C]`, `VXOR`) | 736 | 92 per group × 8 |
| Explicit wait NOPs | 832 | 104 per group × 8 |
| Branches | 160 | 20 per group × 8 |
| Branch delay-slot NOPs | 160 | One after every branch |
| **Total instruction words** | **11,120** | 1,390 per 32×64 group × 8 |

**ANALYTIC.** The 832 explicit wait slots consist of four NOPs for each of 16 dot slices (64/group), plus ten around each row-group correction (40/group). The 160 branch-delay NOPs are separate. The four rows and four slices account for 16 dot slices per K group; the block contains eight K groups. This makes the largest obvious fixed per-position VU issue demand the 3,072 INT4 decode instructions and 2,048 dot MAC instructions. The count alone does not say which issues overlap or stall.

## Source locators

**HOST.** In the canonical source, `unpack_preloaded` and `load_unpack` are lines 36–69; `dot_and_accumulate` is lines 71–109; the 4×4 loops and correction are lines 111–204; dispatch and position handling are lines 213–335. The shared-DMEM layout, 4 KiB limit and 2,184-byte linked instruction text are documented in `benchmarks/n64/q6_integrated_probe/DESIGN.md:111–126`. The source declares packed 4-bit weights and uses the same file in the comparison probe.

## Residuals

**UNCLEAN residual list:** static counts are source-derived and have no physical instruction trace; loop-pair opportunities depend on target PC alignment and RSP pairing rules; accumulator and flag readiness remain unverified; SP DMA and single-port DMEM contention are not represented by instruction counts; the Count clock in the existing pilot is nominal and uncalibrated; no candidate was implemented or checked against output fixtures. There is no independent review and no clean-data claim.
