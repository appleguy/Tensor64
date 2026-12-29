/* Exact finite binary32 argmax. IMEM 800+, beside the Q6 strip.
 * DMEM 000..cff = scores, d00..d1f = lookahead within DMEM only,
 * d40..d6f = partial winners, fc0 = bytes, first ID, prior ID, bits.
 * Never modify Q6 constants at fa0. Result replaces the command. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
_start:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s2, 0xfc8(zero)
    lw s3, 0xfcc(zero)
    ori t0, zero, 0x7fff
    mtc2 t0, $v31.e0
    ori t0, zero, 8
    mtc2 t0, $v31.e1
    ori t0, zero, 0x7f80
    mtc2 t0, $v31.e2
    ori t0, zero, 0x8000
    mtc2 t0, $v31.e3
    vxor $v00, $v00, $v00
    vxor $v11, $v11, $v11
    vxor $v12, $v12, $v12
    vxor $v13, $v13, $v13
    vor $v10, $v00, $v31.e3
    move a0, zero
    move t0, s1
.irp i,0,1,2,3,4,5,6,7
    mtc2 t0, $v14.e\i
    addiu t0, t0, 1
    lsv $v02, 2*\i, 4*\i, a0
    lsv $v03, 2*\i, 4*\i+2, a0
.endr
    addiu a0, a0, 32

    /* Compare signed keys +magnitude or -magnitude. Negative zero and
     * positive zero both become key 0. Preserve the original in DMEM.
     * v10:v11 winner keys, v12 IDs, v13 maximum absolute high halves.
     * Load the next 8 scores while operating on the current eight. */
.Lscan:
    vand $v04, $v02, $v31.e0
    lsv $v20, 0, 0, a0
    vsubc $v05, $v00, $v03
    lsv $v21, 0, 2, a0
    vsub $v06, $v00, $v04
    lsv $v20, 2, 4, a0
    vge $v13, $v13, $v04
    lsv $v21, 2, 6, a0
    vlt $v07, $v02, $v00
    lsv $v20, 4, 8, a0
    vmrg $v08, $v05, $v03
    lsv $v21, 4, 10, a0
    vmrg $v09, $v06, $v04
    lsv $v20, 6, 12, a0
    /* VSUBC supplies the unsigned low borrow to VLT when highs tie.
     * Strict comparison means an equal later row cannot replace a win. */
    vsubc $v07, $v11, $v08
    lsv $v21, 6, 14, a0
    vlt $v07, $v10, $v09
    lsv $v20, 8, 16, a0
    vmrg $v11, $v08, $v11
    lsv $v21, 8, 18, a0
    vmrg $v10, $v09, $v10
    lsv $v20, 10, 20, a0
    vmrg $v12, $v14, $v12
    lsv $v21, 10, 22, a0
    vadd $v14, $v14, $v31.e1
    lsv $v20, 12, 24, a0
    lsv $v21, 12, 26, a0
    lsv $v20, 14, 28, a0
    lsv $v21, 14, 30, a0
    vor $v02, $v20, $v00
    addiu a0, a0, 32
    sltu t0, s0, a0
    beqz t0, .Lscan
    vor $v03, $v21, $v00

    vge $v07, $v13, $v31.e2
    ori a1, zero, 0xd40
    sqv $v10, 0, 0, a1
    sqv $v11, 0, 16, a1
    sqv $v12, 0, 32, a1
    cfc2 t0, $1
    andi t0, t0, 255
    bnez t0, .Linvalid
    move s4, s2
    /* Previous winner is already the earliest occurrence in its prefix.
     * With no prefix use INT32_MIN, below every finite key. */
    bltz s2, .Lreduce
    lui s5, 0x8000
    sll s5, s3, 1
    srl s5, s5, 1
    sra t0, s3, 31
    xor s5, s5, t0
    subu s5, s5, t0
.Lreduce:
    lhu t0, 0(a1)
    lhu t1, 16(a1)
    lhu t2, 32(a1)
    sll t0, t0, 16
    or t0, t0, t1
    slt t3, s5, t0
    bnez t3, .Lreplace
    sltu t4, t2, s4
    bne s5, t0, .Lnext
    nop
    beqz t4, .Lnext
    nop
.Lreplace:
    move s4, t2
    move s5, t0
.Lnext:
    addiu a1, a1, 2
    sltiu t3, a1, 0xd50
    bnez t3, .Lreduce
    nop
    beq s2, s4, .Ldone
    subu t0, s4, s1
    sll t0, t0, 2
    lw s3, 0(t0)
.Ldone:
    ori t1, zero, 0x6801
    sw s4, 0xfc8(zero)
    sw s3, 0xfcc(zero)
    sw t1, 0xfc0(zero)
    break
    nop
.Linvalid:
    ori t1, zero, 0x6802
    sw t1, 0xfc0(zero)
    break
    nop
.balign 8
