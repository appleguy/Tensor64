/* Binary32 gate -> signed Q24 sigmoid magnitude encoded as binary32.
 * IMEM 800+, DMEM 000..7ff scores, 800..f4f knot table, f50..f9f
 * scratch, fc0 command. Preserve the low projection and fa0 constants. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
_start:
    ori s0, zero, 0
    ori s1, zero, 0x800
    lui s2, 0x0080
    lui s3, 0x00ff
    ori s3, s3, 0xffff
    lui s4, 0x3f80            /* FP32 1.0 */
    lui s5, 0x8000
    lui s6, 0x4190             /* |gate| >= 18 */
    ori s7, zero, 0xf50
    ori t0, zero, 0x8000
    ori t1, zero, 0x4000
    ori t2, zero, 1
    mtc2 t0, $v31.e0
    mtc2 t1, $v31.e1
    mtc2 t2, $v31.e2
    vxor $v00, $v00, $v00
    vor $v30, $v00, $v31.e0
.Lgroup:
    move a0, s0
    addiu s0, s0, 32
    move a1, s7
.Lgate:
    lw t0, 0(a0)
    addiu a0, a0, 4
    sll t1, t0, 1
    srl t2, t1, 24
    and t3, t0, s3          /* Bit 23 will be set unconditionally. */
    sltiu t4, t2, 129
    beqz t4, .Llarge
    or t3, t3, s2
    /* |gate| < 4. Step 1/64, fraction truncated to 16 bits. */
    sltiu t4, t2, 97
    bnez t4, .Lknot
    move t5, zero
    ori t4, zero, 128
    subu t4, t4, t2
    srlv t5, t3, t4
.Lknot:
    srl t4, t5, 14
    andi t4, t4, 0x7fc
    lw t6, 0x800(t4)
    lw t7, 0x804(t4)
    sh t5, 0(a1)
    srl t8, t6, 24
    subu t7, t6, t7
    sh t8, 16(a1)
    sh t7, 32(a1)
    and t6, t6, s3
    and t0, t0, s5
    or t6, t6, t0
    /* 1.0's bits minus base, with the sign retained by modular subtraction.
     * One Q24 step is one binary32 ULP between 0.5 and 1. */
    subu t6, s4, t6
    sh t6, 48(a1)
    srl t6, t6, 16
    sh t6, 64(a1)
    bne a0, s0, .Lgate
    addiu a1, a1, 2

    /* u in [0,65535], p = floor(u*(65536-u)/65536).
     * Round (d*u + curvature*p)/65536 with an unsigned d by splitting
     * it into (d-32768) + 16384 + 16384. Read ACC middle without clamp. */
    lqv $v01, 0, 0, s7
    lqv $v02, 0, 16, s7
    lqv $v03, 0, 32, s7
    lqv $v09, 0, 48, s7
    lqv $v10, 0, 64, s7
    vsubc $v04, $v00, $v01
    vxor $v05, $v03, $v30
    vmudl $v06, $v01, $v04
    vmudn $v07, $v30, $v31.e2
    vmadn $v07, $v01, $v05
    vmadn $v07, $v01, $v31.e1
    vmadn $v07, $v01, $v31.e1
    vmadn $v07, $v06, $v02
    vsar $v08, COP2_ACC_MD
    /* Unsigned low correction, carry into high. The high half is
     * 3f00..3f80 or bf00..bf80, so signed VADD cannot saturate. */
    vaddc $v11, $v09, $v08
    vadd $v12, $v10, $v00
    addiu a0, s0, -32
    .irp n,0,2,4,6,8,10,12,14
    ssv $v12, \n, 2*\n, a0
    ssv $v11, \n, 2*\n+2, a0
    .endr
    bne s0, s1, .Lgroup
    nop
    ori t0, zero, 0x5121
    sw t0, 0xfc0(zero)
    break
    nop

.Llarge:
    /* [4,8): index = 128 + |gate| * 32. */
    addiu t4, t2, -129
    lui t5, 0x0080
    beqz t4, .Lknot
    addu t5, t5, t3
    /* [8,18): index = 320 + |gate| * 8. Saturate before addressing
     * the table, even for a rejected input caught by the CPU check. */
    srl t1, t1, 1
    sltu t4, t1, s6
    beqz t4, .Lknot
    lui t5, 464
    ori t4, zero, 131
    subu t4, t4, t2
    srlv t3, t3, t4
    lui t5, 320
    b .Lknot
    addu t5, t5, t3
.balign 8
