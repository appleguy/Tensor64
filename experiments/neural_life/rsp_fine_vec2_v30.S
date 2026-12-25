#include <rsp_queue.inc>
/* V30 schedule: issue the next scalar address ahead of VEQ; pair the
 * previous VADD with the next load without moving loads across VEQ/VMRG.
 * SGI RSP Programmer's Guide rev. 1.0, pp. 39-40, 43-45: in-order
 * SU/VU pairing, scalar-side vector memory and register hazards.
 * V20: actual 8-lane neighbor comparisons + phase transition + afterglow.
 * 64x8 cells; 72x10 packed u16 halo, 512 u16 seed/energy metadata,
 * 512 u16 result. 2464B SP DMA in, 1024B DMA out. No extra scratch.
 * Every vector lane operates on one independent tissue cell.
 */
.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
#if LIFE_VEC2_DIRECT_SCATTER
RSPQ_DefineCommand LifeFineVec2_Run, 12
#else
RSPQ_DefineCommand LifeFineVec2_Run, 8
#endif
#if LIFE_VEC2_ODD_COPY
RSPQ_DefineCommand LifeFineVec2_CopyOdd, 8
#endif
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState
#if LIFE_VEC2_RSP_META
.balign 16
/* Lane j hash offset (j*747796405) mod 8192. */
LF2_LaneOff:
    .half 0x0000,0x17b5,0x0f6a,0x071f,0x1ed4,0x1689,0x0e3e,0x05f3
#endif
.bss
.align 4
LF2_HALO: .space 1440
LF2_META: .space 1024
LF2_OUT:  .space 1024

.text
LifeFineVec2_Run:
    move s7,ra
#if LIFE_VEC2_DIRECT_SCATTER
    move s5,a1        # phase destination physical
    move s6,a2        # energy destination physical
#else
    move s5,a1        # result output physical
#endif
    move s0,a0
#if LIFE_VEC2_RSP_META
    li s4,%lo(LF2_HALO)
    li t0,DMA_SIZE(1280,1)
    move t1,zero
    jal DMAIn
    nop
    # Raw-phase packet: phase[10][72] at 0, energy at 720, limits at 1232,
    # hash0 at 1264. Build LF2_META, then expand phase rows in place.
    vxor $v00,$v00,$v00
    li a0,512
    mtc2 a0,$v01.e0
    vadd $v01,$v00,$v01.e0
    li a0,256
    mtc2 a0,$v02.e0
    vadd $v02,$v00,$v02.e0
    li a0,1
    mtc2 a0,$v03.e0
    li a0,0x0a1d
    mtc2 a0,$v04.e0
    li a0,0x1c00
    mtc2 a0,$v05.e0
    li a0,0x03ff
    mtc2 a0,$v06.e0
    li a0,0x1fff
    mtc2 a0,$v07.e0
    li a0,-1200
    mtc2 a0,$v08.e0
#if LIFE_TILE_DICE
    li a0,7081        # 3481 a row
#else
    li a0,-2032
#endif
    mtc2 a0,$v09.e0
    li a0,-600
    mtc2 a0,$v29.e0
    li t0,%lo(LF2_LaneOff)
    lqv $v10,0,0,t0
    li t0,%lo(LF2_HALO)
    lhu a0,1264(t0)
    mtc2 a0,$v14.e0
    vadd $v11,$v10,$v14.e0
    vand $v11,$v11,$v07.e0
    li t2,%lo(LF2_HALO)
    addiu t2,t2,720
    li t3,%lo(LF2_META)
    li t4,%lo(LF2_HALO)
    addiu t4,t4,1232
    li s1,8
.balign 8
LF2_M_Row:
luv $v19,0,8,t2
luv $v15,0,0,t2
vxor $v16,$v11,$v04.e0
lbu a0,0(t4)
vadd $v12,$v11,$v29.e0
vadd $v11,$v11,$v08.e0
lbu a2,2(t4)
vmudm $v19,$v19,$v01
lbu a3,3(t4)
vand $v18,$v16,$v05.e0
addiu s1,s1,-1
vmudm $v15,$v15,$v01
lbu a1,1(t4)
mtc2 a0,$v13.e0
vand $v17,$v16,$v06.e0
vxor $v20,$v12,$v04.e0
addiu t4,t4,4
vlt $v18,$v18,$v03.e0
vmrg $v18,$v01,$v00
vlt $v17,$v17,$v13.e0
vmrg $v17,$v02,$v00
vand $v22,$v20,$v05.e0
vand $v21,$v20,$v06.e0
vor $v15,$v15,$v18
vxor $v24,$v11,$v04.e0
vlt $v22,$v22,$v03.e0
vmrg $v22,$v01,$v00
vor $v15,$v15,$v17
vand $v26,$v24,$v05.e0
vlt $v21,$v21,$v13.e0
luv $v23,0,16,t2
vmrg $v21,$v02,$v00
mtc2 a1,$v13.e0
vadd $v12,$v11,$v29.e0
vlt $v26,$v26,$v03.e0
vmrg $v26,$v01,$v00
vand $v25,$v24,$v06.e0
vor $v19,$v19,$v22
vmudm $v23,$v23,$v01
vxor $v28,$v12,$v04.e0
vlt $v25,$v25,$v13.e0
vmrg $v25,$v02,$v00
vor $v23,$v23,$v26
vor $v19,$v19,$v21
vand $v31,$v28,$v05.e0
vadd $v11,$v11,$v08.e0
vor $v23,$v23,$v25
vand $v30,$v28,$v06.e0
vlt $v31,$v31,$v03.e0
vmrg $v31,$v01,$v00
vxor $v16,$v11,$v04.e0
vlt $v30,$v30,$v13.e0
luv $v27,0,24,t2
vmrg $v30,$v02,$v00
mtc2 a2,$v13.e0
vadd $v12,$v11,$v29.e0
vand $v18,$v16,$v05.e0
vmudm $v27,$v27,$v01
sqv $v15,0,0,t3
sqv $v19,0,16,t3
vand $v17,$v16,$v06.e0
vxor $v20,$v12,$v04.e0
vlt $v18,$v18,$v03.e0
vmrg $v18,$v01,$v00
vlt $v17,$v17,$v13.e0
vmrg $v17,$v02,$v00
vand $v22,$v20,$v05.e0
vor $v27,$v27,$v31
vand $v21,$v20,$v06.e0
vadd $v11,$v11,$v08.e0
vlt $v22,$v22,$v03.e0
vmrg $v22,$v01,$v00
vlt $v21,$v21,$v13.e0
luv $v19,0,40,t2
vmrg $v21,$v02,$v00
mtc2 a3,$v13.e0
luv $v15,0,32,t2
vxor $v24,$v11,$v04.e0
vor $v27,$v27,$v30
vmudm $v19,$v19,$v01
vadd $v12,$v11,$v29.e0
vand $v26,$v24,$v05.e0
vmudm $v15,$v15,$v01
sqv $v27,0,48,t3
vor $v19,$v19,$v22
luv $v27,0,56,t2
vxor $v28,$v12,$v04.e0
vlt $v26,$v26,$v03.e0
vmrg $v26,$v01,$v00
sqv $v23,0,32,t3
luv $v23,0,48,t2
vand $v25,$v24,$v06.e0
vand $v30,$v28,$v06.e0
addiu t2,t2,64
vor $v15,$v15,$v18
vand $v31,$v28,$v05.e0
vlt $v25,$v25,$v13.e0
vmrg $v25,$v02,$v00
vmudm $v23,$v23,$v01
vlt $v31,$v31,$v03.e0
vmrg $v31,$v01,$v00
vmudm $v27,$v27,$v01
vor $v23,$v23,$v26
vlt $v30,$v30,$v13.e0
vmrg $v30,$v02,$v00
vor $v27,$v27,$v31
vor $v15,$v15,$v17
vor $v19,$v19,$v21
vor $v23,$v23,$v25
vor $v27,$v27,$v30
vadd $v11,$v11,$v09.e0
sqv $v15,0,64,t3
sqv $v19,0,80,t3
sqv $v23,0,96,t3
sqv $v27,0,112,t3
vand $v11,$v11,$v07.e0
bnez s1,LF2_M_Row
addiu t3,t3,128
    # Expand raw phase bytes (72 B/row) to the 72x10 u16 halo in place,
    # descending rows, 8-byte blocks to aligned 16-byte words.
    li t2,%lo(LF2_HALO)
    addiu t2,t2,208
    li t3,%lo(LF2_HALO)
    addiu t3,t3,720
luv $v02,0,440,t2
luv $v03,0,448,t2
luv $v04,0,456,t2
luv $v05,0,464,t2
luv $v06,0,472,t2
vmudm $v02,$v02,$v01
luv $v07,0,480,t2
vmudm $v03,$v03,$v01
luv $v08,0,488,t2
vmudm $v04,$v04,$v01
vmudm $v05,$v05,$v01
vmudm $v06,$v06,$v01
luv $v09,0,496,t2
sqv $v02,0,576,t3
vmudm $v07,$v07,$v01
luv $v02,0,504,t2
vmudm $v08,$v08,$v01
sqv $v03,0,592,t3
luv $v03,0,368,t2
vmudm $v09,$v09,$v01
sqv $v04,0,608,t3
luv $v04,0,376,t2
vmudm $v02,$v02,$v01
sqv $v05,0,624,t3
luv $v05,0,384,t2
vmudm $v03,$v03,$v01
sqv $v06,0,640,t3
luv $v06,0,392,t2
vmudm $v04,$v04,$v01
sqv $v07,0,656,t3
luv $v07,0,400,t2
vmudm $v05,$v05,$v01
sqv $v08,0,672,t3
luv $v08,0,408,t2
vmudm $v06,$v06,$v01
sqv $v09,0,688,t3
luv $v09,0,416,t2
vmudm $v07,$v07,$v01
sqv $v02,0,704,t3
luv $v02,0,424,t2
vmudm $v08,$v08,$v01
sqv $v03,0,432,t3
luv $v03,0,432,t2
vmudm $v09,$v09,$v01
sqv $v04,0,448,t3
luv $v04,0,296,t2
vmudm $v02,$v02,$v01
sqv $v05,0,464,t3
luv $v05,0,304,t2
vmudm $v03,$v03,$v01
sqv $v06,0,480,t3
luv $v06,0,312,t2
vmudm $v04,$v04,$v01
sqv $v07,0,496,t3
luv $v07,0,320,t2
vmudm $v05,$v05,$v01
sqv $v08,0,512,t3
luv $v08,0,328,t2
vmudm $v06,$v06,$v01
sqv $v09,0,528,t3
luv $v09,0,336,t2
vmudm $v07,$v07,$v01
sqv $v02,0,544,t3
luv $v02,0,344,t2
vmudm $v08,$v08,$v01
sqv $v03,0,560,t3
luv $v03,0,352,t2
vmudm $v09,$v09,$v01
sqv $v04,0,288,t3
luv $v04,0,360,t2
vmudm $v02,$v02,$v01
sqv $v05,0,304,t3
luv $v05,0,224,t2
vmudm $v03,$v03,$v01
sqv $v06,0,320,t3
luv $v06,0,232,t2
vmudm $v04,$v04,$v01
sqv $v07,0,336,t3
luv $v07,0,240,t2
vmudm $v05,$v05,$v01
sqv $v08,0,352,t3
luv $v08,0,248,t2
vmudm $v06,$v06,$v01
sqv $v09,0,368,t3
luv $v09,0,256,t2
vmudm $v07,$v07,$v01
sqv $v02,0,384,t3
luv $v02,0,264,t2
vmudm $v08,$v08,$v01
sqv $v03,0,400,t3
luv $v03,0,272,t2
vmudm $v09,$v09,$v01
sqv $v04,0,416,t3
luv $v04,0,280,t2
vmudm $v02,$v02,$v01
sqv $v05,0,144,t3
luv $v05,0,288,t2
vmudm $v03,$v03,$v01
sqv $v06,0,160,t3
luv $v06,0,152,t2
vmudm $v04,$v04,$v01
sqv $v07,0,176,t3
luv $v07,0,160,t2
vmudm $v05,$v05,$v01
sqv $v08,0,192,t3
luv $v08,0,168,t2
vmudm $v06,$v06,$v01
sqv $v09,0,208,t3
luv $v09,0,176,t2
vmudm $v07,$v07,$v01
sqv $v02,0,224,t3
luv $v02,0,184,t2
vmudm $v08,$v08,$v01
sqv $v03,0,240,t3
luv $v03,0,192,t2
vmudm $v09,$v09,$v01
sqv $v04,0,256,t3
luv $v04,0,200,t2
vmudm $v02,$v02,$v01
sqv $v05,0,272,t3
luv $v05,0,208,t2
vmudm $v03,$v03,$v01
sqv $v06,0,0,t3
luv $v06,0,216,t2
vmudm $v04,$v04,$v01
sqv $v07,0,16,t3
luv $v07,0,80,t2
vmudm $v05,$v05,$v01
sqv $v08,0,32,t3
luv $v08,0,88,t2
vmudm $v06,$v06,$v01
sqv $v09,0,48,t3
luv $v09,0,96,t2
vmudm $v07,$v07,$v01
sqv $v02,0,64,t3
luv $v02,0,104,t2
vmudm $v08,$v08,$v01
sqv $v03,0,80,t3
luv $v03,0,112,t2
vmudm $v09,$v09,$v01
sqv $v04,0,96,t3
luv $v04,0,120,t2
vmudm $v02,$v02,$v01
sqv $v05,0,112,t3
luv $v05,0,128,t2
vmudm $v03,$v03,$v01
sqv $v06,0,128,t3
luv $v06,0,136,t2
vmudm $v04,$v04,$v01
sqv $v07,0,-144,t3
luv $v07,0,144,t2
vmudm $v05,$v05,$v01
sqv $v08,0,-128,t3
luv $v08,0,8,t2
vmudm $v06,$v06,$v01
sqv $v09,0,-112,t3
luv $v09,0,16,t2
vmudm $v07,$v07,$v01
sqv $v02,0,-96,t3
luv $v02,0,24,t2
vmudm $v08,$v08,$v01
sqv $v03,0,-80,t3
luv $v03,0,32,t2
vmudm $v09,$v09,$v01
sqv $v04,0,-64,t3
luv $v04,0,40,t2
vmudm $v02,$v02,$v01
sqv $v05,0,-48,t3
luv $v05,0,48,t2
vmudm $v03,$v03,$v01
sqv $v06,0,-32,t3
luv $v06,0,56,t2
vmudm $v04,$v04,$v01
sqv $v07,0,-16,t3
luv $v07,0,64,t2
vmudm $v05,$v05,$v01
sqv $v08,0,-288,t3
luv $v08,0,72,t2
vmudm $v06,$v06,$v01
sqv $v09,0,-272,t3
luv $v09,0,-64,t2
vmudm $v07,$v07,$v01
sqv $v02,0,-256,t3
luv $v02,0,-56,t2
vmudm $v08,$v08,$v01
sqv $v03,0,-240,t3
luv $v03,0,-48,t2
vmudm $v09,$v09,$v01
sqv $v04,0,-224,t3
luv $v04,0,-40,t2
vmudm $v02,$v02,$v01
sqv $v05,0,-208,t3
luv $v05,0,-32,t2
vmudm $v03,$v03,$v01
sqv $v06,0,-192,t3
luv $v06,0,-24,t2
vmudm $v04,$v04,$v01
sqv $v07,0,-176,t3
luv $v07,0,-16,t2
vmudm $v05,$v05,$v01
sqv $v08,0,-160,t3
luv $v08,0,-8,t2
vmudm $v06,$v06,$v01
sqv $v09,0,-432,t3
luv $v09,0,0,t2
vmudm $v07,$v07,$v01
sqv $v02,0,-416,t3
luv $v02,0,-136,t2
vmudm $v08,$v08,$v01
sqv $v03,0,-400,t3
luv $v03,0,-128,t2
vmudm $v09,$v09,$v01
sqv $v04,0,-384,t3
luv $v04,0,-120,t2
vmudm $v02,$v02,$v01
sqv $v05,0,-368,t3
luv $v05,0,-112,t2
vmudm $v03,$v03,$v01
sqv $v06,0,-352,t3
luv $v06,0,-104,t2
vmudm $v04,$v04,$v01
sqv $v07,0,-336,t3
luv $v07,0,-96,t2
vmudm $v05,$v05,$v01
sqv $v08,0,-320,t3
luv $v08,0,-88,t2
vmudm $v06,$v06,$v01
sqv $v09,0,-304,t3
luv $v09,0,-80,t2
vmudm $v07,$v07,$v01
sqv $v02,0,-576,t3
luv $v02,0,-72,t2
vmudm $v08,$v08,$v01
sqv $v03,0,-560,t3
luv $v03,0,-208,t2
vmudm $v09,$v09,$v01
sqv $v04,0,-544,t3
luv $v04,0,-200,t2
vmudm $v02,$v02,$v01
sqv $v05,0,-528,t3
luv $v05,0,-192,t2
vmudm $v03,$v03,$v01
sqv $v06,0,-512,t3
luv $v06,0,-184,t2
vmudm $v04,$v04,$v01
sqv $v07,0,-496,t3
luv $v07,0,-176,t2
vmudm $v05,$v05,$v01
sqv $v08,0,-480,t3
luv $v08,0,-168,t2
vmudm $v06,$v06,$v01
sqv $v09,0,-464,t3
luv $v09,0,-160,t2
vmudm $v07,$v07,$v01
sqv $v02,0,-448,t3
luv $v02,0,-152,t2
vmudm $v08,$v08,$v01
sqv $v03,0,-720,t3
luv $v03,0,-144,t2
vmudm $v09,$v09,$v01
sqv $v04,0,-704,t3
vmudm $v02,$v02,$v01
sqv $v05,0,-688,t3
sqv $v06,0,-672,t3
vmudm $v03,$v03,$v01
sqv $v07,0,-656,t3
sqv $v08,0,-640,t3
sqv $v09,0,-624,t3
sqv $v02,0,-608,t3
sqv $v03,0,-592,t3
#else
    li s4,%lo(LF2_HALO)
    li t0,DMA_SIZE(2464,1)
    move t1,zero
    jal DMAIn
    nop
#endif
    # Constants broadcast by element-zero selectors.
    vxor $v00,$v00,$v00
    li a0,1
    mtc2 a0,$v20.e0
    vadd $v20,$v00,$v20.e0
    li a0,15
    mtc2 a0,$v21.e0
    vadd $v21,$v00,$v21.e0
    li a0,255
    mtc2 a0,$v22.e0
    vadd $v22,$v00,$v22.e0
    li a0,256
    mtc2 a0,$v23.e0
    vadd $v23,$v00,$v23.e0
#if LIFE_VEC2_DIRECT_SCATTER
    li a0,104
    mtc2 a0,$v24.e0
    vadd $v24,$v00,$v24.e0
    li a0,24
    mtc2 a0,$v25.e0
    vadd $v25,$v00,$v25.e0
#else
    li a0,13
    mtc2 a0,$v24.e0
    vadd $v24,$v00,$v24.e0
    li a0,3
    mtc2 a0,$v25.e0
    vadd $v25,$v00,$v25.e0
#endif
    li a0,20
    mtc2 a0,$v26.e0
    vadd $v26,$v00,$v26.e0
    li a0,45
    mtc2 a0,$v27.e0
    vadd $v27,$v00,$v27.e0
    li a0,140
    mtc2 a0,$v28.e0
    vadd $v28,$v00,$v28.e0
#if LIFE_VEC2_DIRECT_SCATTER
    li a0,64
    mtc2 a0,$v29.e0
    vadd $v29,$v00,$v29.e0
#else
    li a0,8
    mtc2 a0,$v29.e0
    vadd $v29,$v00,$v29.e0
    li a0,4096
    mtc2 a0,$v30.e0
    vadd $v30,$v00,$v30.e0
#endif
    li a0,512
    mtc2 a0,$v31.e0
    vadd $v31,$v00,$v31.e0  # diagonal-gate meta bit 9
    li t2,%lo(LF2_HALO)
    addiu t2,t2,146  # one whole 72-word row + left halo word
#if LIFE_VEC2_DIRECT_SCATTER
    addiu a0,t2,-2
    addiu a1,t2,2
#endif
    li t3,%lo(LF2_META)
#if LIFE_VEC2_DIRECT_SCATTER
    li t4,%lo(LF2_OUT)
    addiu t4,t4,-8
    li t5,%lo(LF2_OUT)
    addiu t5,t5,504
#else
    li t4,%lo(LF2_OUT)
#endif
    li s1,8
.balign 8
LF2_Row:
    li s2,8            # eight 8-cell groups / row
.balign 8
LF2_Group:
#if LIFE_VEC2_DIRECT_SCATTER
    # 45 VU ops / 26 SU ops: loads first, then fully latency-scheduled
    # dependency tree; scalar pointer updates and stores fill pair slots.
    lqv $v01,0,0,t2
    lrv $v01,0,16,t2
    lqv $v11,0,0,t3
    lqv $v03,0,-144,a0
    lqv $v05,0,-144,a1

    lrv $v05,0,-128,a1
    vadd $v02,$v01,$v20.e0
    lqv $v08,0,144,a0
    vand $v14,$v11,$v31.e0
    lqv $v10,0,144,a1
    vand $v13,$v11,$v23.e0
    lrv $v10,0,160,a1
    vand $v12,$v11,$v22.e0
    lqv $v04,0,-144,t2
    vand $v02,$v02,$v21.e0
    lrv $v04,0,-128,t2
    vlt $v14,$v20,$v14
    lqv $v06,0,0,a0
    vlt $v15,$v20,$v13
    lqv $v07,0,0,a1
    vmrg $v15,$v28,$v00
    lrv $v07,0,16,a1
    veq $v05,$v05,$v02
    lqv $v09,0,144,t2
    vmrg $v05,$v20,$v00
    lrv $v09,0,160,t2
    veq $v03,$v03,$v02

    addiu t4,t4,8
    vmrg $v03,$v20,$v00
    addiu t5,t5,8
    veq $v10,$v10,$v02
    addiu t3,t3,16
    vmrg $v10,$v20,$v00
    addiu a0,a0,16
    veq $v08,$v08,$v02
    addiu a1,a1,16
    vmrg $v08,$v20,$v00
    addiu t2,t2,16
    vadd $v03,$v03,$v05
    addiu s2,s2,-1
    veq $v06,$v06,$v02

    vmrg $v06,$v20,$v00
    vadd $v08,$v08,$v10
    veq $v07,$v07,$v02
    vmrg $v07,$v20,$v00
    veq $v04,$v04,$v02
    vmrg $v04,$v20,$v00
    veq $v09,$v09,$v02
    vmrg $v09,$v20,$v00
    vadd $v03,$v03,$v08
    vadd $v04,$v04,$v06
    vmudn $v16,$v12,$v24.e0
    vadd $v07,$v07,$v09
    vmudn $v03,$v03,$v14
    vadd $v16,$v16,$v29.e0
    vadd $v04,$v04,$v07
    vadd $v04,$v04,$v03
    vmudn $v17,$v04,$v26.e0
    vadd $v14,$v04,$v13
    vadd $v17,$v17,$v27.e0
    vlt $v13,$v00,$v14
    vmrg $v19,$v02,$v01
    vlt $v14,$v00,$v04
    vmrg $v18,$v17,$v00
    vmudn $v19,$v19,$v23.e0
    vge $v18,$v18,$v15
    spv $v19,0,0,t4
    vmudn $v17,$v18,$v25.e0
    vadd $v16,$v16,$v17
    bnez s2,LF2_Group
    suv $v16,0,0,t5
    addiu a0,a0,16
    addiu a1,a1,16
    addiu s1,s1,-1
    bnez s1,LF2_Row
    addiu t2,t2,16
#else
    # Center 8 phases, exact lane identity for unaligned 16-bit base.
    lqv $v01,0,0,t2
    lrv $v01,0,16,t2
    vadd $v02,$v01,$v20.e0
    vand $v02,$v02,$v21.e0
    vxor $v03,$v03,$v03
    vxor $v07,$v07,$v07
    addiu t9,t2,-146
    lqv $v04,0,0,t9
    lrv $v04,0,16,t9
    addiu t9,t2,-144
    veq $v05,$v04,$v02
    vmrg $v06,$v20,$v00
    vadd $v07,$v07,$v06
    lqv $v04,0,0,t9
    lrv $v04,0,16,t9
    addiu t9,t2,-142
    veq $v05,$v04,$v02
    vmrg $v06,$v20,$v00
    vadd $v03,$v03,$v06
    lqv $v04,0,0,t9
    lrv $v04,0,16,t9
    addiu t9,t2,-2
    veq $v05,$v04,$v02
    vmrg $v06,$v20,$v00
    vadd $v07,$v07,$v06
    lqv $v04,0,0,t9
    lrv $v04,0,16,t9
    addiu t9,t2,2
    veq $v05,$v04,$v02
    vmrg $v06,$v20,$v00
    vadd $v03,$v03,$v06
    lqv $v04,0,0,t9
    lrv $v04,0,16,t9
    addiu t9,t2,142
    veq $v05,$v04,$v02
    vmrg $v06,$v20,$v00
    vadd $v03,$v03,$v06
    lqv $v04,0,0,t9
    lrv $v04,0,16,t9
    addiu t9,t2,144
    veq $v05,$v04,$v02
    vmrg $v06,$v20,$v00
    vadd $v07,$v07,$v06
    lqv $v04,0,0,t9
    lrv $v04,0,16,t9
    addiu t9,t2,146
    veq $v05,$v04,$v02
    vmrg $v06,$v20,$v00
    vadd $v03,$v03,$v06
    lqv $v04,0,0,t9
    lrv $v04,0,16,t9
    veq $v05,$v04,$v02
    vmrg $v06,$v20,$v00
    vadd $v07,$v07,$v06
    # Metadata: hi byte seed (0/1), low byte last excitation (0..255).
    lqv $v08,0,0,t3
    addiu t2,t2,16
    vand $v09,$v08,$v23.e0
    addiu t3,t3,16
    vand $v14,$v08,$v31.e0   # diagonal gate
    vlt $v14,$v00,$v14
    vmrg $v07,$v07,$v00
    vadd $v03,$v03,$v07
    vadd $v10,$v03,$v09
    addiu s2,s2,-1
    vlt $v11,$v00,$v10
    vmrg $v12,$v02,$v01   # next phase
    vmudn $v13,$v03,$v26.e0
    vadd $v13,$v13,$v27.e0
    vlt $v14,$v00,$v03
    vmrg $v15,$v13,$v00   # 0 or 45+20*matches
    vlt $v14,$v15,$v28.e0
    vmrg $v16,$v28,$v15  # max(140,base)
    vlt $v14,$v00,$v09
    vmrg $v15,$v16,$v15  # seeded override
    vand $v17,$v08,$v22.e0
    vmudn $v18,$v17,$v24.e0
    vmudn $v19,$v15,$v25.e0
    addiu t4,t4,16
    vadd $v18,$v18,$v19
    vadd $v18,$v18,$v29.e0
    vmudm $v19,$v18,$v30.e0 # >>4 (4096/65536)
    vmudn $v13,$v12,$v23.e0
    vor $v13,$v13,$v19
    sqv $v13,0,-16,t4
    bnez s2,LF2_Group
    nop
    addiu t2,t2,16  # from 64 cells to next center row at stride 72
    addiu s1,s1,-1
    bnez s1,LF2_Row
    nop
#endif
#if LIFE_VEC2_DIRECT_SCATTER
    move s0,s5
    li s4,%lo(LF2_OUT)
    li t0,DMA_SIZE(64,8)
    li t1,512
    jal DMAOut
    nop
    move s0,s6
    li s4,%lo(LF2_OUT)
    addiu s4,s4,512
    li t0,DMA_SIZE(64,8)
    li t1,512
    jal DMAOut
    nop
#else
    move s0,s5
    li s4,%lo(LF2_OUT)
    li t0,DMA_SIZE(1024,1)
    move t1,zero
    jal DMAOut
    nop
#endif
    jr s7
    nop
#if LIFE_VEC2_ODD_COPY
/* Copy even scanlines to matching odd scanlines with the RSP DMA engine.
 * 480i fine geometry: 512x2 B scanlines, 2048 B even/odd pair stride, 24
 * rows per band (8 chunks of 3 rows = 1024 B x 3 at pitch 2048). Arguments:
 * a0 even physical address (24-bit), a1 chunk count. LF2_HALO..LF2_OUT is
 * reused as a 3-row staging buffer (3072 B). */
LifeFineVec2_CopyOdd:
    move s7,ra
    move s0,a0
    li t1,2048          # pair stride bytes
    li t0,0x23ff        # DMA_SIZE(1024,3): 3 rows of 1024 B
    li s5,5120          # 3*pair_stride - 1024 (next even row after odd)
LF2_CopyChunk:
    jal DMAIn
    li s4,%lo(LF2_HALO)
    addiu s0,s0,1024    # matching odd scanline
    jal DMAOut
    li s4,%lo(LF2_HALO)
    addiu a1,a1,-1
    bnez a1,LF2_CopyChunk
    addu s0,s0,s5       # next even row (delay slot; harmless on exit)
    jr s7
    nop
#endif
