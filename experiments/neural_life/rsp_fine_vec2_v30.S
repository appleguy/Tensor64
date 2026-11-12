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
RSPQ_DefineCommand LifeFineVec2_Run, 8
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState
.bss
.align 4
LF2_HALO: .space 1440
LF2_META: .space 1024
LF2_OUT:  .space 1024

.text
LifeFineVec2_Run:
    move s7,ra
    move s5,a1
    move s0,a0
    li s4,%lo(LF2_HALO)
    li t0,DMA_SIZE(2464,1)
    move t1,zero
    jal DMAIn
    nop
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
    li a0,13
    mtc2 a0,$v24.e0
    vadd $v24,$v00,$v24.e0
    li a0,3
    mtc2 a0,$v25.e0
    vadd $v25,$v00,$v25.e0
    li a0,20
    mtc2 a0,$v26.e0
    vadd $v26,$v00,$v26.e0
    li a0,45
    mtc2 a0,$v27.e0
    vadd $v27,$v00,$v27.e0
    li a0,140
    mtc2 a0,$v28.e0
    vadd $v28,$v00,$v28.e0
    li a0,8
    mtc2 a0,$v29.e0
    vadd $v29,$v00,$v29.e0
    li a0,4096
    mtc2 a0,$v30.e0
    vadd $v30,$v00,$v30.e0
    li a0,512
    mtc2 a0,$v31.e0
    vadd $v31,$v00,$v31.e0  # diagonal-gate meta bit 9
    li t2,%lo(LF2_HALO)
    addiu t2,t2,146  # one whole 72-word row + left halo word
    li t3,%lo(LF2_META)
    li t4,%lo(LF2_OUT)
    li s1,8
LF2_Row:
    li s2,8            # eight 8-cell groups / row
LF2_Group:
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
    move s0,s5
    li s4,%lo(LF2_OUT)
    li t0,DMA_SIZE(1024,1)
    move t1,zero
    jal DMAOut
    nop
    jr s7
    nop
