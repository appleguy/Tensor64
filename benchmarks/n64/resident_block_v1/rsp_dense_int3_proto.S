/* Build-only dense INT3 unpack prototype; NOT used by the INT4 benchmark.
 * Direct RSP entry, no DMA/queue. Caller contract for future validation:
 * DMEM 0x000..0x0bf = one 192B bitplane tile; output 0x100..0x4ff =
 * column-major uint16[64][8] biased codes 0..7. The .data constants must be
 * loaded at their linked DMEM addresses. No signed correction/FP16 scale.
 * Decode all eight column vectors before any later VMUDH/VMADH MAC chain:
 * VMUDL destroys the accumulator. LPV gives byte<<8; multiply-high-low
 * by 2^(k+1), then mask bit0, selects original byte bit(7-k).
 */
#include <rsp.inc>
    .set noreorder
    .set at
    .data
    .org 0x500
I3_CONSTS:
    .half 2,2,2,2,2,2,2,2
    .half 4,4,4,4,4,4,4,4
    .half 8,8,8,8,8,8,8,8
    .half 16,16,16,16,16,16,16,16
    .half 32,32,32,32,32,32,32,32
    .half 64,64,64,64,64,64,64,64
    .half 128,128,128,128,128,128,128,128
    .half 256,256,256,256,256,256,256,256
    .half 1,1,1,1,1,1,1,1
    .text
    .globl _start
_start:
    li t0, %lo(I3_CONSTS)
    lqv $v16,0,0x00,t0
    lqv $v17,0,0x10,t0
    lqv $v18,0,0x20,t0
    lqv $v19,0,0x30,t0
    lqv $v20,0,0x40,t0
    lqv $v21,0,0x50,t0
    lqv $v22,0,0x60,t0
    lqv $v23,0,0x70,t0
    lqv $v31,0,0x80,t0
    ctc2 zero,COP2_CTRL_VCO
    li t8,0
    li t9,0x100
    li t7,8
.macro decode4 s0,s1,s2,s3,d0,d1,d2,d3
    /* Four independent lanes of column work hide each VU result hazard. */
    vmudl \d0,$v12,\s0
    vmudl \d1,$v12,\s1
    vmudl \d2,$v12,\s2
    vmudl \d3,$v12,\s3
    vand \d0,\d0,$v31
    vand \d1,\d1,$v31
    vand \d2,\d2,$v31
    vand \d3,\d3,$v31
    vmudl $v08,$v13,\s0
    vmudl $v09,$v13,\s1
    vmudl $v10,$v13,\s2
    vmudl $v11,$v13,\s3
    vand $v08,$v08,$v31
    vand $v09,$v09,$v31
    vand $v10,$v10,$v31
    vand $v11,$v11,$v31
    vadd $v08,$v08,$v08
    vadd $v09,$v09,$v09
    vadd $v10,$v10,$v10
    vadd $v11,$v11,$v11
    vmudl $v24,$v14,\s0
    vmudl $v25,$v14,\s1
    vmudl $v26,$v14,\s2
    vmudl $v27,$v14,\s3
    vand $v24,$v24,$v31
    vand $v25,$v25,$v31
    vand $v26,$v26,$v31
    vand $v27,$v27,$v31
    vadd $v24,$v24,$v24
    vadd $v25,$v25,$v25
    vadd $v26,$v26,$v26
    vadd $v27,$v27,$v27
    vadd $v24,$v24,$v24
    vadd $v25,$v25,$v25
    vadd $v26,$v26,$v26
    vadd $v27,$v27,$v27
    vadd \d0,\d0,$v08
    vadd \d1,\d1,$v09
    vadd \d2,\d2,$v10
    vadd \d3,\d3,$v11
    vadd \d0,\d0,$v24
    vadd \d1,\d1,$v25
    vadd \d2,\d2,$v26
    vadd \d3,\d3,$v27
.endm
.Lgroup:
    lpv $v12,0,0x00,t8
    lpv $v13,0,0x08,t8
    lpv $v14,0,0x10,t8
    vxor $v15,$v15,$v15
    decode4 $v16,$v17,$v18,$v19,$v00,$v01,$v02,$v03
    decode4 $v20,$v21,$v22,$v23,$v04,$v05,$v06,$v07
    sqv $v00,0,0x00,t9
    sqv $v01,0,0x10,t9
    sqv $v02,0,0x20,t9
    sqv $v03,0,0x30,t9
    sqv $v04,0,0x40,t9
    sqv $v05,0,0x50,t9
    sqv $v06,0,0x60,t9
    sqv $v07,0,0x70,t9
    addiu t8,24
    addiu t9,128
    addiu t7,-1
    bgtz t7,.Lgroup
    nop
    break
