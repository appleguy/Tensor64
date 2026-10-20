#include <rsp_queue.inc>

/* ROM 1a experimental packed-weight probe overlay.
 *
 * A command handles one 8-row x 64-column tile.  Packed input is the same
 * tiled nibble layout used by rsp_scaled_i4.S.  The decoded tile is expanded
 * once into DMEM as 64 vectors of eight rows, then reused for k activations.
 * k<=8 needs 1024 bytes of activation DMEM and 256 bytes of output DMEM.
 *
 * Modes 0/1 are grouped and symmetric INT4. Mode 2 decodes signed two's-
 * complement INT2 (four values per byte) into the same resident dense layout.
 * The CPU applies each format's exact scale/oracle contract. This is not the
 * promoted kernel.
 */

#define P_ACT   (%lo(P_ACT_BUF))
#define P_PACK  (%lo(P_PACK_BUF))
#define P_DENSE (%lo(P_DENSE_BUF))
#define P_OUT   (%lo(P_OUT_BUF))
#define P_CANARY (%lo(P_CANARY_BUF))
#define P_CONST (%lo(P_CONST_DATA))

.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand Probe_Run, 32
    RSPQ_DefineCommand Probe_Preload, 16
    RSPQ_DefineCommand Probe_Compute, 8
    RSPQ_DefineCommand Probe_Store, 8
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
    .globl P_STATE, P_ACT_BUF, P_PACK_BUF, P_DENSE_BUF, P_OUT_BUF
    .globl P_CANARY_BUF, P_CONST_DATA
P_STATE:
P_ACT_BUF:    .ds.b 0x400  /* k<=8 activations: 8 * 64 * sizeof(int16_t) */
P_PACK_BUF:   .ds.b 0x100  /* max packed tile: 8 * 64 / 2 bytes */
P_DENSE_BUF:  .ds.b 0x400  /* decoded tile: 64 vectors * 16 bytes */
P_OUT_BUF:    .ds.b 0x110  /* 8 * 32 result bytes + 8-byte status/padding */
P_CANARY_BUF: .ds.b 0x010
RSPQ_EndSavedState

.align 4
P_CONST_DATA:
    .half 15,15,15,15,15,15,15,15
    .half 4096,4096,4096,4096,4096,4096,4096,4096
    .half 256,256,256,256,256,256,256,256
    .half 16,16,16,16,16,16,16,16
    .half 8,8,8,8,8,8,8,8
    /* INT2 unpack: vmudl multipliers for logical right shifts 2,4,...,14. */
    .half 16384,4096,1024,256,64,16,4,1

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

.macro signedify
    /* For signed mode v31=8; for unsigned mode v31=0.  x^8-8 sign-extends
       a two's-complement nibble without an activation-sum correction. */
    vxor $v00,$v00,$v31
    vsub $v00,$v00,$v31
    vxor $v01,$v01,$v31
    vsub $v01,$v01,$v31
    vxor $v02,$v02,$v31
    vsub $v02,$v02,$v31
    vxor $v03,$v03,$v31
    vsub $v03,$v03,$v31
    vxor $v04,$v04,$v31
    vsub $v04,$v04,$v31
    vxor $v05,$v05,$v31
    vsub $v05,$v05,$v31
    vxor $v06,$v06,$v31
    vsub $v06,$v06,$v31
    vxor $v07,$v07,$v31
    vsub $v07,$v07,$v31
    vxor $v08,$v08,$v31
    vsub $v08,$v08,$v31
    vxor $v09,$v09,$v31
    vsub $v09,$v09,$v31
    vxor $v10,$v10,$v31
    vsub $v10,$v10,$v31
    vxor $v11,$v11,$v31
    vsub $v11,$v11,$v31
    vxor $v12,$v12,$v31
    vsub $v12,$v12,$v31
    vxor $v13,$v13,$v31
    vsub $v13,$v13,$v31
    vxor $v14,$v14,$v31
    vsub $v14,$v14,$v31
    vxor $v15,$v15,$v31
    vsub $v15,$v15,$v31
.endm

.macro store_16 base
    sqv $v00, 0, 0x00, \base
    sqv $v01, 0, 0x10, \base
    sqv $v02, 0, 0x20, \base
    sqv $v03, 0, 0x30, \base
    sqv $v04, 0, 0x40, \base
    sqv $v05, 0, 0x50, \base
    sqv $v06, 0, 0x60, \base
    sqv $v07, 0, 0x70, \base
    sqv $v08, 0, 0x80, \base
    sqv $v09, 0, 0x90, \base
    sqv $v10, 0, 0xa0, \base
    sqv $v11, 0, 0xb0, \base
    sqv $v12, 0, 0xc0, \base
    sqv $v13, 0, 0xd0, \base
    sqv $v14, 0, 0xe0, \base
    sqv $v15, 0, 0xf0, \base
.endm

.macro sign_extend_2bit
    vxor $v00,$v00,$v31
    vsub $v00,$v00,$v31
    vxor $v01,$v01,$v31
    vsub $v01,$v01,$v31
    vxor $v02,$v02,$v31
    vsub $v02,$v02,$v31
    vxor $v03,$v03,$v31
    vsub $v03,$v03,$v31
    vxor $v04,$v04,$v31
    vsub $v04,$v04,$v31
    vxor $v05,$v05,$v31
    vsub $v05,$v05,$v31
    vxor $v06,$v06,$v31
    vsub $v06,$v06,$v31
    vxor $v07,$v07,$v31
    vsub $v07,$v07,$v31
.endm

.macro store_8 base
    sqv $v00, 0, 0x00, \base
    sqv $v01, 0, 0x10, \base
    sqv $v02, 0, 0x20, \base
    sqv $v03, 0, 0x30, \base
    sqv $v04, 0, 0x40, \base
    sqv $v05, 0, 0x50, \base
    sqv $v06, 0, 0x60, \base
    sqv $v07, 0, 0x70, \base
.endm

Probe_Run:
    /* a0 packed tile, a1 [k][64] int16 activations, a2 [k][8] int32 output,
       a3 k, extra arg mode at command byte 16. */
    move s7, ra
    move s5, a0
    move s3, a1
    move s2, a2
    move s6, a3
    lw   s1, CMD_ADDR(16,32)
    move s0, s3
    li   s4, P_ACT
    sll  t0, s6, 7
    addiu t0, -1
    move t1, zero
    jal  DMAIn
    nop
    move s0, s5
    li   s4, P_PACK
    li   t0, 255
    li   t2, 2
    bne  s1, t2, .Lrun_weight_size_ready
    nop
    li   t0, 127
.Lrun_weight_size_ready:
    move t1, zero
    jal  DMAIn
    nop
    jal  .Lcompute
    nop
    move s0, s2
    li   s4, P_OUT
    sll  t0, s6, 5
    addiu t0, 7
    move t1, zero
    jal  DMAOut
    nop
    move ra, s7
    jr   ra
    nop

Probe_Preload:
    /* a0 packed tile, a1 [k][64] activations, a2 k. */
    move s7, ra
    move s5, a0
    move s3, a1
    move s6, a2
    move s1, a3
    move s0, s3
    li   s4, P_ACT
    sll  t0, s6, 7
    addiu t0, -1
    move t1, zero
    jal  DMAIn
    nop
    move s0, s5
    li   s4, P_PACK
    li   t0, 255
    li   t2, 2
    bne  s1, t2, .Lpreload_weight_size_ready
    nop
    li   t0, 127
.Lpreload_weight_size_ready:
    move t1, zero
    jal  DMAIn
    nop
    move ra, s7
    jr   ra
    nop

Probe_Compute:
    /* a0 k, a1 mode; inputs remain resident from Probe_Preload.
     * a0 is the first command word: bits 24-31 carry the overlay/command id
     * (0x22 here), so keep only k. An unmasked k = 0x22000001 ran the dot
     * loop ~570M times, wrapped P_OUT stores over the rspq DMEM queue and
     * crashed ROM 1a v2b/v2d on the console (rspq_syncpoint_wait timeout). */
    move s7, ra
    andi s6, a0, 0xFF
    move s1, a1
    jal  .Lcompute
    nop
    move ra, s7
    jr   ra
    nop

Probe_Store:
    /* a0 output RDRAM address, a1 k; stores the resident compute result. */
    move s7, ra
    move s2, a0
    move s6, a1
    move s0, s2
    li   s4, P_OUT
    sll  t0, s6, 5
    addiu t0, 7
    move t1, zero
    jal  DMAOut
    nop
    move ra, s7
    jr   ra
    nop

.Lcompute:
    /* Decode once, then run one dot per activation against the resident tile. */
    li   t0, P_CANARY
    li   t1, 0x13579bdf
    sw   t1, 0(t0)
    sw   t1, 4(t0)
    sw   t1, 8(t0)
    sw   t1, 12(t0)
    li   t0, P_CONST
    lqv  $v24, 0, 0x00, t0
    lqv  $v25, 0, 0x10, t0
    lqv  $v26, 0, 0x20, t0
    lqv  $v27, 0, 0x30, t0
    vxor $v30, $v30, $v30
    li   t0, 2
    beq  s1, t0, .Lint2_setup
    nop
    beqz s1, .Lunsigned_mode
    nop
    li   t0, 8
    mtc2 t0, $v31.e0
    vor  $v31, $v30, $v31.e0
    b    .Lmode_ready
    nop
.Lunsigned_mode:
    vxor $v31, $v31, $v31
.Lmode_ready:
    ctc2 zero, COP2_CTRL_VCO
    li   t8, P_PACK
    li   t9, P_DENSE

    unpack_4words 0x00,0x10,0x20,0x30
    signedify
    store_16 t9
    addiu t9, 0x100
    unpack_4words 0x40,0x50,0x60,0x70
    signedify
    store_16 t9
    addiu t9, 0x100
    unpack_4words 0x80,0x90,0xa0,0xb0
    signedify
    store_16 t9
    addiu t9, 0x100
    unpack_4words 0xc0,0xd0,0xe0,0xf0
    signedify
    store_16 t9
    b    .Ldecode_done
    nop

.Lint2_setup:
    li   t0, 3
    mtc2 t0, $v24.e0
    vor  $v24, $v30, $v24.e0
    li   t0, 2
    mtc2 t0, $v31.e0
    vor  $v31, $v30, $v31.e0
    ctc2 zero, COP2_CTRL_VCO
    li   t8, P_PACK
    li   t9, P_DENSE
    /* Do not use libdragon vsrl/vsrl8 here: they multiply by vshift/vshift8
     * ($v30/$v31), which .Lcompute overwrites (zero / mode constant). That
     * zeroed columns 1-7 and failed every INT2 case on the console (v2e). */
    li   t0, P_CONST
    lqv  $v25, 0, 0x50, t0
    li   t6, 8
.Lint2_unpack_loop:
    lqv  $v16, 0, 0x00, t8
    vand $v00, $v16, $v24
    vmudl $v01, $v16, $v25.e0
    vmudl $v02, $v16, $v25.e1
    vmudl $v03, $v16, $v25.e2
    vmudl $v04, $v16, $v25.e3
    vmudl $v05, $v16, $v25.e4
    vmudl $v06, $v16, $v25.e5
    vmudl $v07, $v16, $v25.e6
    vand $v01, $v01, $v24
    vand $v02, $v02, $v24
    vand $v03, $v03, $v24
    vand $v04, $v04, $v24
    vand $v05, $v05, $v24
    vand $v06, $v06, $v24
    vand $v07, $v07, $v24
    sign_extend_2bit
    store_8 t9
    addiu t8, 16
    addiu t9, 0x80
    addiu t6, -1
    bnez t6, .Lint2_unpack_loop
    nop

.Ldecode_done:

    move t4, zero
.Lk_loop:
    li   t0, P_DENSE
    li   t1, P_ACT
    sll  t2, t4, 7
    addu t1, t1, t2
    lqv  $v20, 0, 0x00, t1
    lqv  $v16, 0, 0x00, t0
    lqv  $v17, 0, 0x10, t0
    lqv  $v18, 0, 0x20, t0
    lqv  $v19, 0, 0x30, t0
    vmudh $v28, $v16, $v20.e0
    vmadh $v28, $v17, $v20.e1
    vmadh $v28, $v18, $v20.e2
    vmadh $v28, $v19, $v20.e3
    lqv  $v16, 0, 0x40, t0
    lqv  $v17, 0, 0x50, t0
    lqv  $v18, 0, 0x60, t0
    lqv  $v19, 0, 0x70, t0
    vmadh $v28, $v16, $v20.e4
    vmadh $v28, $v17, $v20.e5
    vmadh $v28, $v18, $v20.e6
    vmadh $v28, $v19, $v20.e7
    addiu t0, 0x80
    addiu t1, 0x10
    li   t5, 7
.Ldot_chunk:
    lqv  $v20, 0, 0x00, t1
    lqv  $v16, 0, 0x00, t0
    lqv  $v17, 0, 0x10, t0
    lqv  $v18, 0, 0x20, t0
    lqv  $v19, 0, 0x30, t0
    vmadh $v28, $v16, $v20.e0
    vmadh $v28, $v17, $v20.e1
    vmadh $v28, $v18, $v20.e2
    vmadh $v28, $v19, $v20.e3
    lqv  $v16, 0, 0x40, t0
    lqv  $v17, 0, 0x50, t0
    lqv  $v18, 0, 0x60, t0
    lqv  $v19, 0, 0x70, t0
    vmadh $v28, $v16, $v20.e4
    vmadh $v28, $v17, $v20.e5
    vmadh $v28, $v18, $v20.e6
    vmadh $v28, $v19, $v20.e7
    addiu t0, 0x80
    addiu t1, 0x10
    addiu t5, -1
    bnez t5, .Ldot_chunk
    nop
    vsar $v29, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    sll  t1, t4, 5
    li   t0, P_OUT
    addu t0, t0, t1
    sqv  $v29, 0, 0x00, t0
    sqv  $v30, 0, 0x10, t0
    addiu t4, 1
    sltu t2, t4, s6
    bnez t2, .Lk_loop
    nop
    li   t0, P_CANARY
    li   t1, 0x13579bdf
    lw   t2, 0(t0)
    bne  t2, t1, .Lcanary_bad
    nop
    lw   t2, 4(t0)
    bne  t2, t1, .Lcanary_bad
    nop
    lw   t2, 8(t0)
    bne  t2, t1, .Lcanary_bad
    nop
    lw   t2, 12(t0)
    bne  t2, t1, .Lcanary_bad
    nop
    move t2, zero
    b    .Lcanary_status
    nop
.Lcanary_bad:
    li   t2, 1
.Lcanary_status:
    sll  t3, s6, 5
    li   t0, P_OUT
    addu t0, t0, t3
    sw   t2, 0(t0)
    sw   t2, 4(t0)
    jr   ra
    nop
