/* Four K or AV groups in one launch. Same command as attention.S, group zero.
 * At each extraction, store the previous vector under the current shift.
 * The first provisional store is overwritten in DMEM before the return.
 * Codex GPT-6 · rsp-moves · 01a2cd09-4ef9-7771-b952-2640331c5670 */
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
    lw s4, 0xfd0(zero)
    lw s5, 0xfd4(zero)
    lw s6, 0xfd8(zero)
    lw s7, 0xfdc(zero)
    lw fp, 0xfe0(zero)
    lw gp, 0xfe4(zero)
    ori v0, zero, 4
    move v1, s3
    move a3, s1
    srl k0, s5, 1
    srl t0, s5, 2
    addu k0, k0, t0
    sll k1, k0, 1
    ori t0, zero, 2304
    subu k1, t0, k1
    .balign 8
head:
    sll t1, s4, 1
    sll t2, s4, 2
    addu t2, t2, t1
    addiu t2, t2, -1
    mtc0 zero, $0
    mtc0 s0, $1
    mtc0 t2, $2
    ori t3, zero, 128
    mtc2 t3, $v31.e0
    vxor $v30, $v30, $v30
    sll t7, s4, 3
    addiu t7, t7, -1
    ori t8, zero, 0x400
    move t6, s7
    move t9, s7
    sltiu t5, s4, 32
    mtc0 t8, $0
    mtc0 s1, $1
    mtc0 t7, $2
.Ltile:
1:
    mfc0 t0, $4
    andi t0, t0, 0x0c
    bnez t0, 1b
    nop
    move a0, t8
    addiu s3, s3, -1
    beqz s3, .Llast
    addu s1, s1, fp
    xor t8, t8, s6
    mtc0 t8, $0
    mtc0 s1, $1
    mtc0 t7, $2
.Llast:
    move a1, zero
    ori a2, zero, 3
.Lquery:
    move t2, a0
    move t3, s4
    bnez t5, small
    vmudn $v29, $v30, $v30
    .balign 8
bulk:
    lqv $v00, 0, 0, a1
    lpv $v08, 0, 0, t2
    lpv $v09, 0, 8, t2
    lpv $v10, 0, 16, t2
    lpv $v11, 0, 24, t2
    lpv $v12, 0, 32, t2
    vmacf $v29, $v08, $v00.e0
    lpv $v13, 0, 40, t2
    vmacf $v29, $v09, $v00.e1
    lpv $v14, 0, 48, t2
    vmacf $v29, $v10, $v00.e2
    lpv $v15, 0, 56, t2
    vmacf $v29, $v11, $v00.e3
    lqv $v01, 0, 16, a1
    lpv $v16, 0, 64, t2
    vmacf $v29, $v12, $v00.e4
    lpv $v17, 0, 72, t2
    vmacf $v29, $v13, $v00.e5
    lpv $v18, 0, 80, t2
    vmacf $v29, $v14, $v00.e6
    lpv $v19, 0, 88, t2
    vmacf $v29, $v15, $v00.e7
    lpv $v08, 0, 96, t2
    vmacf $v29, $v16, $v01.e0
    lpv $v09, 0, 104, t2
    vmacf $v29, $v17, $v01.e1
    lpv $v10, 0, 112, t2
    vmacf $v29, $v18, $v01.e2
    lpv $v11, 0, 120, t2
    vmacf $v29, $v19, $v01.e3
    lqv $v02, 0, 32, a1
    lpv $v12, 0, 128, t2
    vmacf $v29, $v08, $v01.e4
    lpv $v13, 0, 136, t2
    vmacf $v29, $v09, $v01.e5
    lpv $v14, 0, 144, t2
    vmacf $v29, $v10, $v01.e6
    lpv $v15, 0, 152, t2
    vmacf $v29, $v11, $v01.e7
    lpv $v16, 0, 160, t2
    vmacf $v29, $v12, $v02.e0
    lpv $v17, 0, 168, t2
    vmacf $v29, $v13, $v02.e1
    lpv $v18, 0, 176, t2
    vmacf $v29, $v14, $v02.e2
    lpv $v19, 0, 184, t2
    vmacf $v29, $v15, $v02.e3
    lqv $v03, 0, 48, a1
    lpv $v08, 0, 192, t2
    vmacf $v29, $v16, $v02.e4
    lpv $v09, 0, 200, t2
    vmacf $v29, $v17, $v02.e5
    lpv $v10, 0, 208, t2
    vmacf $v29, $v18, $v02.e6
    lpv $v11, 0, 216, t2
    vmacf $v29, $v19, $v02.e7
    lpv $v12, 0, 224, t2
    vmacf $v29, $v08, $v03.e0
    lpv $v13, 0, 232, t2
    vmacf $v29, $v09, $v03.e1
    lpv $v14, 0, 240, t2
    vmacf $v29, $v10, $v03.e2
    lpv $v15, 0, 248, t2
    vmacf $v29, $v11, $v03.e3
    vmacf $v29, $v12, $v03.e4
    addiu t3, t3, -32
    vmacf $v29, $v13, $v03.e5
    addiu t2, t2, 256
    vmacf $v29, $v14, $v03.e6
    sltiu t4, t3, 32
    vmacf $v29, $v15, $v03.e7
    beqz t4, bulk
    addiu a1, a1, 64
    beqz t3, extract
    nop
    .balign 8
small:
    lqv $v00, 0, 0, a1
    lpv $v08, 0, 0, t2
    lpv $v09, 0, 8, t2
    lpv $v10, 0, 16, t2
    lpv $v11, 0, 24, t2
    lpv $v12, 0, 32, t2
    vmacf $v29, $v08, $v00.e0
    lpv $v13, 0, 40, t2
    vmacf $v29, $v09, $v00.e1
    lpv $v14, 0, 48, t2
    vmacf $v29, $v10, $v00.e2
    lpv $v15, 0, 56, t2
    vmacf $v29, $v11, $v00.e3
    vmacf $v29, $v12, $v00.e4
    addiu t3, t3, -8
    vmacf $v29, $v13, $v00.e5
    addiu t2, t2, 64
    vmacf $v29, $v14, $v00.e6
    vmacf $v29, $v15, $v00.e7
    bnez t3, small
    addiu a1, a1, 16
extract:
    ssv $v20, 0, 2, t9
    vsar $v24, COP2_ACC_HI
    ssv $v20, 2, 6, t9
    vsar $v25, COP2_ACC_MD
    ssv $v20, 4, 10, t9
    vsar $v26, COP2_ACC_LO
    ssv $v20, 6, 14, t9
    ssv $v20, 8, 18, t9
    vmudn $v28, $v24, $v31.e0
    ssv $v20, 10, 22, t9
    vmudn $v27, $v25, $v31.e0
    ssv $v20, 12, 26, t9
    vmudl $v26, $v26, $v31.e0
    ssv $v20, 14, 30, t9
    vmudl $v25, $v25, $v31.e0
    ssv $v21, 0, 0, t9
    ssv $v21, 2, 4, t9
    ssv $v21, 4, 8, t9
    vor $v20, $v27, $v26
    ssv $v21, 6, 12, t9
    ssv $v21, 8, 16, t9
    ssv $v21, 10, 20, t9
    ssv $v21, 12, 24, t9
    ssv $v21, 14, 28, t9
    addiu a2, a2, -1
    vor $v21, $v28, $v25
    move t9, t6
    bnez a2, .Lquery
    addiu t6, t6, 32
    bnez s3, .Ltile
    subu t1, t6, s7
    ssv $v20, 0, 2, t9
    ssv $v20, 2, 6, t9
    ssv $v20, 4, 10, t9
    ssv $v20, 6, 14, t9
    ssv $v20, 8, 18, t9
    ssv $v20, 10, 22, t9
    ssv $v20, 12, 26, t9
    ssv $v20, 14, 30, t9
    ssv $v21, 0, 0, t9
    ssv $v21, 2, 4, t9
    ssv $v21, 4, 8, t9
    ssv $v21, 6, 12, t9
    ssv $v21, 8, 16, t9
    ssv $v21, 10, 20, t9
    ssv $v21, 12, 24, t9
    ssv $v21, 14, 28, t9
    addiu t1, t1, -1
    mtc0 s7, $0
    mtc0 s2, $1
    mtc0 t1, $3
    addiu v0, v0, -1
    addu s0, s0, k0
    addu a3, a3, gp
    addu s2, s2, k1
    move s3, v1
1:
    mfc0 t0, $4
    andi t0, t0, 0x0c
    bnez t0, 1b
    nop
    bnez v0, head
    move s1, a3
    break
    nop
    .balign 8
