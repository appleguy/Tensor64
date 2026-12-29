/* Generated signed Q6 head strip, entry 0. Low IMEM through 0x6b7.
 * Fixed t64-kernels schedule II 66, q6.json zhash dabeb9d0d497e220.
 * Keep this choice separate from the ordinary Q6 down kernel.
 *
 * Caller joins a FRESH 288 B activation at 0 and first 1664 B weight
 * at 0x240 before every launch. Command at 0xfc0 and raw stride 96
 * follow the existing 13/9 tile driver. The next block overwrites the
 * activation, so split its first 256 bytes in place. SPV writes the
 * even bytes then the shifted odd bytes. Leave the corrections intact.
 * No changes to RDRAM inputs, host fold, upper selector or 0xfa0. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.balign 8
.globl _start
_start:
    lw a0, 0xfcc(zero)
    ori t0, zero, 256
    mtc2 t0, $v30.e0
    addiu a1, a0, 256
split:
    lqv $v00, 0, 0, a0
    lqv $v01, 0, 16, a0
    lqv $v02, 0, 32, a0
    lqv $v03, 0, 48, a0
    vmudn $v04, $v00, $v30.e0
    vmudn $v05, $v01, $v30.e0
    vmudn $v06, $v02, $v30.e0
    vmudn $v07, $v03, $v30.e0
    spv $v00, 0, 0, a0
    spv $v04, 0, 8, a0
    spv $v01, 0, 16, a0
    spv $v05, 0, 24, a0
    spv $v02, 0, 32, a0
    spv $v06, 0, 40, a0
    spv $v03, 0, 48, a0
    spv $v07, 0, 56, a0
    addiu a0, a0, 64
    bne a0, a1, split
    nop
    /* v10 masks and v12 factors survive all tiles. */
    ori t0, zero, 1920
    mtc2 t0, $v10.e0
    ori t0, zero, 6144
    mtc2 t0, $v10.e1
    ori t0, zero, 1536
    mtc2 t0, $v10.e2
    ori t0, zero, 768
    mtc2 t0, $v10.e3
    mtc2 zero, $v10.e4
    mtc2 zero, $v10.e5
    mtc2 zero, $v10.e6
    mtc2 zero, $v10.e7
    ori t0, zero, 128
    mtc2 t0, $v12.e0
    ori t0, zero, 2048
    mtc2 t0, $v12.e1
    ori t0, zero, 65408
    mtc2 t0, $v12.e2
    ori t0, zero, 512
    mtc2 t0, $v12.e3
    ori t0, zero, 65024
    mtc2 t0, $v12.e4
    ori t0, zero, 8192
    mtc2 t0, $v12.e5
    ori t0, zero, 16384
    mtc2 t0, $v12.e6
    ori t0, zero, 65280
    mtc2 t0, $v12.e7
#include "../v6_head_pipeline/strip.S"

/* s6 activation, s2 current weight, s3 current raw return.
 * The group loop stores intermediates into consumed bytes of this
 * weight bank. No access to the alternate DMA bank. */
pipeline_tile:
    move t0, s6
    move t1, s2
    move t2, s3
    addiu t3, zero, 16
    addiu t6, t0, 1
    addiu t5, t0, 256
    addiu t4, t1, 1024
    addiu t7, t1, 1536
    vxor $v31, $v31, $v31
    vor $v11, $v31, $v12.e6
    addiu t3, t3, -1
    lpv $v08, 0, 8, t6
    lpv $v09, 0, 0, t6
    lpv $v01, 0, 0, t0
    lpv $v25, 0, 8, t0
    vmulf $v24, $v08, $v12.e3
    addiu t6, t6, 16
    vmulf $v31, $v09, $v12.e1
    addiu t1, t1, 96
    vmacf $v19, $v08, $v12.e4
    vmulf $v26, $v25, $v12.e0
    vmulf $v31, $v25, $v12.e5
    luv $v09, 0, -64, t1
    vmacf $v28, $v08, $v12.e4
    luv $v20, 0, -16, t1
    vmulf $v31, $v01, $v12.e1
    luv $v02, 0, -56, t1
    vmacf $v07, $v25, $v12.e2
    luv $v14, 0, -96, t1
    vand $v04, $v09, $v10.e0
    luv $v22, 0, -24, t1
    vmulf $v31, $v01, $v12.e6
    luv $v18, 0, -32, t1
    vand $v16, $v20, $v10.e0
    addiu t0, t0, 16
    vand $v15, $v02, $v10.e1
    luv $v23, 0, -88, t1
    vmacf $v01, $v08, $v12.e7
    lsv $v25, 0, 0, t5
    vmudh $v31, $v14, $v26.e0
    lpv $v13, 0, -8, t1
    vmadh $v31, $v16, $v07.e7
    luv $v03, 0, -40, t1
    vand $v00, $v23, $v10.e0
    luv $v29, 0, -72, t1
    vmadh $v31, $v22, $v26.e6
    luv $v21, 0, -8, t1
    vmadh $v31, $v04, $v07.e3
    lpv $v08, 0, -32, t1
    vmadh $v31, $v11, $v25.e0
    addiu t5, t5, 2
    vmadh $v31, $v00, $v07.e1
    lpv $v17, 0, -56, t1
    vmadh $v31, $v03, $v26.e5
    luv $v27, 0, -48, t1
    vmadh $v31, $v23, $v26.e1
    vand $v25, $v21, $v10.e1
    vand $v16, $v17, $v10.e3
    lpv $v04, 0, -80, t1
    vmadh $v31, $v09, $v26.e3
    vand $v09, $v27, $v10.e0
    vand $v17, $v13, $v10.e3
    vmadh $v31, $v16, $v01.e2
    luv $v06, 0, -80, t1
    vmadh $v31, $v20, $v26.e7
    vmadh $v31, $v09, $v07.e4
    vmadh $v31, $v17, $v01.e6
    vand $v16, $v06, $v10.e1
    vmadh $v31, $v29, $v26.e2
    vmadh $v31, $v06, $v24.e0
    vmadh $v31, $v02, $v24.e2
    vmadh $v31, $v16, $v19.e0
    vmadh $v31, $v18, $v24.e4
    vand $v09, $v14, $v10.e0
    vmadh $v31, $v27, $v26.e4
    vand $v05, $v06, $v10.e2
    vand $v06, $v18, $v10.e1
    vand $v27, $v18, $v10.e2
    vand $v23, $v03, $v10.e0
    vand $v26, $v29, $v10.e0
    vand $v20, $v04, $v10.e3
    vand $v16, $v22, $v10.e0
    vmadh $v31, $v09, $v07.e0
    vmadh $v31, $v23, $v07.e5
    vmadh $v31, $v26, $v07.e2
    vand $v22, $v08, $v10.e3
    vmadh $v31, $v16, $v07.e6
    vmadh $v31, $v25, $v19.e6
    vand $v29, $v02, $v10.e2
    vmadh $v31, $v05, $v28.e0
    vmadh $v31, $v06, $v19.e4
    vand $v16, $v21, $v10.e2
    vmadh $v31, $v27, $v28.e4
    vmadh $v31, $v20, $v01.e0
    vmadh $v31, $v15, $v19.e2
    vmadh $v31, $v16, $v28.e6
    vmadh $v31, $v29, $v28.e2
.balign 8
/* Keep the order and branch delay slot. VAND writes ACC.LO only
 * while VMADH owns the upper two parts of the accumulator. */
group_loop:
    vmadh $v31, $v22, $v01.e4
    lpv $v08, 0, 8, t6
    vmadh $v31, $v21, $v24.e6
    lpv $v09, 0, 0, t6
    vsar $v02, COP2_ACC_MD
    lpv $v01, 0, 0, t0
    vsar $v03, COP2_ACC_HI
    lpv $v25, 0, 8, t0
    vmulf $v24, $v08, $v12.e3
    addiu t6, t6, 16
    vmulf $v31, $v09, $v12.e1
    addiu t1, t1, 96
    vmacf $v19, $v08, $v12.e4
    sqv $v02, 0, -176, t1
    vmulf $v26, $v25, $v12.e0
    sqv $v03, 0, -192, t1
    vmulf $v31, $v25, $v12.e5
    luv $v09, 0, -64, t1
    vmacf $v28, $v08, $v12.e4
    luv $v20, 0, -16, t1
    vmulf $v31, $v01, $v12.e1
    luv $v02, 0, -56, t1
    vmacf $v07, $v25, $v12.e2
    luv $v14, 0, -96, t1
    vand $v04, $v09, $v10.e0
    luv $v22, 0, -24, t1
    vmulf $v31, $v01, $v12.e6
    luv $v18, 0, -32, t1
    vand $v16, $v20, $v10.e0
    addiu t0, t0, 16
    vand $v15, $v02, $v10.e1
    luv $v23, 0, -88, t1
    vmacf $v01, $v08, $v12.e7
    lsv $v25, 0, 0, t5
    vmudh $v31, $v14, $v26.e0
    lpv $v13, 0, -8, t1
    vmadh $v31, $v16, $v07.e7
    luv $v03, 0, -40, t1
    vand $v00, $v23, $v10.e0
    luv $v29, 0, -72, t1
    vmadh $v31, $v22, $v26.e6
    luv $v21, 0, -8, t1
    vmadh $v31, $v04, $v07.e3
    lpv $v08, 0, -32, t1
    vmadh $v31, $v11, $v25.e0
    addiu t5, t5, 2
    vmadh $v31, $v00, $v07.e1
    lpv $v17, 0, -56, t1
    vmadh $v31, $v03, $v26.e5
    luv $v27, 0, -48, t1
    vmadh $v31, $v23, $v26.e1
    addiu t3, t3, -1
    vand $v25, $v21, $v10.e1
    vand $v16, $v17, $v10.e3
    lpv $v04, 0, -80, t1
    vmadh $v31, $v09, $v26.e3
    vand $v09, $v27, $v10.e0
    vand $v17, $v13, $v10.e3
    vmadh $v31, $v16, $v01.e2
    luv $v06, 0, -80, t1
    vmadh $v31, $v20, $v26.e7
    vmadh $v31, $v09, $v07.e4
    vmadh $v31, $v17, $v01.e6
    vand $v16, $v06, $v10.e1
    vmadh $v31, $v29, $v26.e2
    vmadh $v31, $v06, $v24.e0
    vmadh $v31, $v02, $v24.e2
    vmadh $v31, $v16, $v19.e0
    vmadh $v31, $v18, $v24.e4
    vand $v09, $v14, $v10.e0
    vmadh $v31, $v27, $v26.e4
    vand $v05, $v06, $v10.e2
    vand $v06, $v18, $v10.e1
    vand $v27, $v18, $v10.e2
    vand $v23, $v03, $v10.e0
    vand $v26, $v29, $v10.e0
    vand $v20, $v04, $v10.e3
    vand $v16, $v22, $v10.e0
    vmadh $v31, $v09, $v07.e0
    vmadh $v31, $v23, $v07.e5
    vmadh $v31, $v26, $v07.e2
    vand $v22, $v08, $v10.e3
    vmadh $v31, $v16, $v07.e6
    vmadh $v31, $v25, $v19.e6
    vand $v29, $v02, $v10.e2
    vmadh $v31, $v05, $v28.e0
    vmadh $v31, $v06, $v19.e4
    vand $v16, $v21, $v10.e2
    vmadh $v31, $v27, $v28.e4
    vmadh $v31, $v20, $v01.e0
    vmadh $v31, $v15, $v19.e2
    vmadh $v31, $v16, $v28.e6
    bgtz t3, group_loop
    vmadh $v31, $v29, $v28.e2
    vmadh $v31, $v22, $v01.e4
    vmadh $v31, $v21, $v24.e6
    vsar $v02, COP2_ACC_MD
    vsar $v03, COP2_ACC_HI
    addiu t6, t6, 16
    addiu t1, t1, 96
    sqv $v02, 0, -176, t1
    sqv $v03, 0, -192, t1
    nop
    nop
    nop
    nop
    nop
    nop
    addiu t0, t0, 16
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    addiu t5, t5, 2
    /* Signed group scales, then split the eight 32-bit results. */
    lpv $v00, 0, 0, t7
    lqv $v01, 0, -1024, t4
    lqv $v02, 0, -1008, t4
    lpv $v03, 0, 8, t7
    lqv $v04, 0, -928, t4
    lqv $v05, 0, -912, t4
    vmudn $v31, $v02, $v00
    lpv $v06, 0, 16, t7
    vmadh $v31, $v01, $v00
    lqv $v07, 0, -832, t4
    lqv $v08, 0, -816, t4
    vmadn $v31, $v05, $v03
    lpv $v09, 0, 24, t7
    vmadh $v31, $v04, $v03
    lqv $v13, 0, -736, t4
    lqv $v14, 0, -720, t4
    vmadn $v31, $v08, $v06
    lpv $v15, 0, 32, t7
    vmadh $v31, $v07, $v06
    lqv $v16, 0, -640, t4
    lqv $v17, 0, -624, t4
    vmadn $v31, $v14, $v09
    lpv $v18, 0, 40, t7
    vmadh $v31, $v13, $v09
    lqv $v19, 0, -544, t4
    lqv $v20, 0, -528, t4
    vmadn $v31, $v17, $v15
    lpv $v21, 0, 48, t7
    vmadh $v31, $v16, $v15
    lqv $v22, 0, -448, t4
    lqv $v23, 0, -432, t4
    vmadn $v31, $v20, $v18
    lpv $v24, 0, 56, t7
    vmadh $v31, $v19, $v18
    lqv $v25, 0, -352, t4
    lqv $v26, 0, -336, t4
    vmadn $v31, $v23, $v21
    lpv $v27, 0, 64, t7
    vmadh $v31, $v22, $v21
    lqv $v28, 0, -256, t4
    lqv $v29, 0, -240, t4
    vmadn $v31, $v26, $v24
    lpv $v30, 0, 72, t7
    vmadh $v31, $v25, $v24
    lqv $v02, 0, -160, t4
    lqv $v00, 0, -144, t4
    vmadn $v31, $v29, $v27
    lpv $v01, 0, 80, t7
    vmadh $v31, $v28, $v27
    lqv $v05, 0, -64, t4
    lqv $v03, 0, -48, t4
    vmadn $v31, $v00, $v30
    lpv $v04, 0, 88, t7
    vmadh $v31, $v02, $v30
    lqv $v08, 0, 32, t4
    lqv $v06, 0, 48, t4
    vmadn $v31, $v03, $v01
    lpv $v07, 0, 96, t7
    vmadh $v31, $v05, $v01
    lqv $v14, 0, 128, t4
    lqv $v09, 0, 144, t4
    vmadn $v31, $v06, $v04
    lpv $v13, 0, 104, t7
    vmadh $v31, $v08, $v04
    lqv $v17, 0, 224, t4
    lqv $v15, 0, 240, t4
    vmadn $v31, $v09, $v07
    lpv $v16, 0, 112, t7
    vmadh $v31, $v14, $v07
    lqv $v20, 0, 320, t4
    lqv $v18, 0, 336, t4
    vmadn $v31, $v15, $v13
    lpv $v19, 0, 120, t7
    vmadh $v31, $v17, $v13
    lqv $v23, 0, 416, t4
    lqv $v21, 0, 432, t4
    vmadn $v31, $v18, $v16
    vmadh $v31, $v20, $v16
    nop
    vmadn $v31, $v21, $v19
    vmadh $v31, $v23, $v19
    vsar $v22, COP2_ACC_HI
    vsar $v26, COP2_ACC_MD
    nop
    nop
    nop
    vmudl $v31, $v26, $v12.e5
    vmadm $v31, $v22, $v12.e5
    vsar $v24, COP2_ACC_MD
    vsar $v25, COP2_ACC_LO
    nop
    nop
    sqv $v24, 0, 0, t2
    sqv $v25, 0, 16, t2
    jr ra
    nop
.balign 8
