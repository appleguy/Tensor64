#include <rsp_queue.inc>

# Diagnostic-only compute isolation overlay for Tensor64 physical calibration.
# This overlay intentionally does not modify rsp_gemv_i4v.S, so the production
# kernel source/hash/command ABI remain stable. Its inner vector loop is checked
# instruction-for-instruction against the production .Lv_block by unit tests.

#define GP_ACT   (%lo(GP_STATE) + 0x000)
#define GP_W     (%lo(GP_STATE) + 0x080)
#define GP_OUT   (%lo(GP_STATE) + 0x480)
#define GP_CONST (%lo(GP_CONST_DATA))

    .set noreorder
    .set at

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand GemvProbeCmd_Preload, 8
    RSPQ_DefineCommand GemvProbeCmd_Compute, 8
    RSPQ_DefineCommand GemvProbeCmd_Store, 8
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
GP_STATE: .ds.b 0x500
RSPQ_EndSavedState

    .align 4
GP_CONST_DATA:
    .half 0x000F, 0x000F, 0x000F, 0x000F, 0x000F, 0x000F, 0x000F, 0x000F
    .half 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096
    .half 256, 256, 256, 256, 256, 256, 256, 256
    .half 16, 16, 16, 16, 16, 16, 16, 16

    .text

.macro unpack_4words off0, off1, off2, off3
    lqv  $v03, 0, \off0, t8
    lqv  $v07, 0, \off1, t8
    lqv  $v11, 0, \off2, t8
    lqv  $v15, 0, \off3, t8
    vand  $v00, $v03, $v24
    vand  $v04, $v07, $v24
    vand  $v08, $v11, $v24
    vand  $v12, $v15, $v24
    vmudl $v01, $v03, $v25
    vmudl $v05, $v07, $v25
    vmudl $v09, $v11, $v25
    vmudl $v13, $v15, $v25
    vand  $v01, $v01, $v24
    vand  $v05, $v05, $v24
    vand  $v09, $v09, $v24
    vand  $v13, $v13, $v24
    vmudl $v02, $v03, $v26
    vmudl $v06, $v07, $v26
    vmudl $v10, $v11, $v26
    vmudl $v14, $v15, $v26
    vand  $v02, $v02, $v24
    vand  $v06, $v06, $v24
    vand  $v10, $v10, $v24
    vand  $v14, $v14, $v24
    vmudl $v03, $v03, $v27
    vmudl $v07, $v07, $v27
    vmudl $v11, $v11, $v27
    vmudl $v15, $v15, $v27
.endm

GemvProbeCmd_Preload:
    move s7, ra
    move s0, a0
    li   s4, GP_W
    li   t0, 1023
    move t1, zero
    jal  DMAIn
    nop
    move s0, a1
    li   s4, GP_ACT
    li   t0, 127
    move t1, zero
    jal  DMAIn
    nop
    move ra, s7
    jr   ra
    nop

GemvProbeCmd_Compute:
    # The RSPQ overlay+command ID occupies a0[31:24]. The first command
    # argument shares this word, so extract only the low repeat-count bits.
    # Each repeat is exactly 32 rows * 64 columns = 2,048 MACs.
    andi s6, a0, 0xFFFF
    ctc2 zero, COP2_CTRL_VCO
    li   t0, GP_CONST
    lqv  $v24, 0, 0x00, t0
    lqv  $v25, 0, 0x10, t0
    lqv  $v26, 0, 0x20, t0
    lqv  $v27, 0, 0x30, t0
    li   t0, GP_ACT
    lqv  $v16, 0, 0x00, t0
    lqv  $v17, 0, 0x10, t0
    lqv  $v18, 0, 0x20, t0
    lqv  $v19, 0, 0x30, t0
    lqv  $v20, 0, 0x40, t0
    lqv  $v21, 0, 0x50, t0
    lqv  $v22, 0, 0x60, t0
    lqv  $v23, 0, 0x70, t0

.Probe_repeat:
    li   t8, GP_W
    li   t9, GP_OUT
    li   t6, 4
.Probe_block:
    unpack_4words 0x00, 0x10, 0x20, 0x30
    vmudh $v28, $v00, $v16.e0
    vmadh $v28, $v01, $v16.e1
    vmadh $v28, $v02, $v16.e2
    vmadh $v28, $v03, $v16.e3
    vmadh $v28, $v04, $v16.e4
    vmadh $v28, $v05, $v16.e5
    vmadh $v28, $v06, $v16.e6
    vmadh $v28, $v07, $v16.e7
    vmadh $v28, $v08, $v17.e0
    vmadh $v28, $v09, $v17.e1
    vmadh $v28, $v10, $v17.e2
    vmadh $v28, $v11, $v17.e3
    vmadh $v28, $v12, $v17.e4
    vmadh $v28, $v13, $v17.e5
    vmadh $v28, $v14, $v17.e6
    vmadh $v28, $v15, $v17.e7
    vsar $v29, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    unpack_4words 0x40, 0x50, 0x60, 0x70
    vmudh $v28, $v00, $v18.e0
    vmadh $v28, $v01, $v18.e1
    vmadh $v28, $v02, $v18.e2
    vmadh $v28, $v03, $v18.e3
    vmadh $v28, $v04, $v18.e4
    vmadh $v28, $v05, $v18.e5
    vmadh $v28, $v06, $v18.e6
    vmadh $v28, $v07, $v18.e7
    vmadh $v28, $v08, $v19.e0
    vmadh $v28, $v09, $v19.e1
    vmadh $v28, $v10, $v19.e2
    vmadh $v28, $v11, $v19.e3
    vmadh $v28, $v12, $v19.e4
    vmadh $v28, $v13, $v19.e5
    vmadh $v28, $v14, $v19.e6
    vmadh $v28, $v15, $v19.e7
    vsar $v28, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v29, $v29, $v28
    vadd  $v30, $v30, $v31
    unpack_4words 0x80, 0x90, 0xa0, 0xb0
    vmudh $v28, $v00, $v20.e0
    vmadh $v28, $v01, $v20.e1
    vmadh $v28, $v02, $v20.e2
    vmadh $v28, $v03, $v20.e3
    vmadh $v28, $v04, $v20.e4
    vmadh $v28, $v05, $v20.e5
    vmadh $v28, $v06, $v20.e6
    vmadh $v28, $v07, $v20.e7
    vmadh $v28, $v08, $v21.e0
    vmadh $v28, $v09, $v21.e1
    vmadh $v28, $v10, $v21.e2
    vmadh $v28, $v11, $v21.e3
    vmadh $v28, $v12, $v21.e4
    vmadh $v28, $v13, $v21.e5
    vmadh $v28, $v14, $v21.e6
    vmadh $v28, $v15, $v21.e7
    vsar $v28, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v29, $v29, $v28
    vadd  $v30, $v30, $v31
    unpack_4words 0xc0, 0xd0, 0xe0, 0xf0
    vmudh $v28, $v00, $v22.e0
    vmadh $v28, $v01, $v22.e1
    vmadh $v28, $v02, $v22.e2
    vmadh $v28, $v03, $v22.e3
    vmadh $v28, $v04, $v22.e4
    vmadh $v28, $v05, $v22.e5
    vmadh $v28, $v06, $v22.e6
    vmadh $v28, $v07, $v22.e7
    vmadh $v28, $v08, $v23.e0
    vmadh $v28, $v09, $v23.e1
    vmadh $v28, $v10, $v23.e2
    vmadh $v28, $v11, $v23.e3
    vmadh $v28, $v12, $v23.e4
    vmadh $v28, $v13, $v23.e5
    vmadh $v28, $v14, $v23.e6
    vmadh $v28, $v15, $v23.e7
    vsar $v28, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v29, $v29, $v28
    vadd  $v30, $v30, $v31
    sqv  $v29, 0, 0x00, t9
    sqv  $v30, 0, 0x10, t9
    addiu t8, 256
    addiu t9, 32
    addiu t6, -1
    bnez t6, .Probe_block
    nop
    addiu s6, -1
    bnez s6, .Probe_repeat
    nop
    jr ra
    nop

GemvProbeCmd_Store:
    move s0, a0
    li   s4, GP_OUT
    li   t0, 127
    move t1, zero
    j DMAOut
    nop
