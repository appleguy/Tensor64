#include <rsp_queue.inc>

.set noreorder
.data
RSPQ_BeginOverlayHeader
RSPQ_DefineCommand PlanetGeometryRun, 8
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState

.bss
.balign 16
Packets: .space 1024
Attributes: .space 128

.text
PlanetGeometryRun:
    move s7,ra
    move s0,a0
    sll t0,a1,6
    addiu t0,t0,-1
    move t1,zero
    li s4,%lo(Packets)
    move s5,s4
    addu s6,s4,t0
    jal DMAIn
    li s3,%lo(Attributes)
    li t0,4096
    mtc2 t0,$v14.e0

Triangle:
    lqv $v00,0,0,s5  # First corner, signed Q4
    lqv $v01,0,16,s5
    lqv $v02,0,32,s5
    lqv $v03,0,48,s5 # HY, -MY, MX, -HX, invHY, y fraction
    vsubc $v15,$v00,$v00
    vsub $v01,$v01,$v00
    lw s0,60(s5)
    vsub $v02,$v02,$v00

    # Signed Q4 times signed Q12 gives a Q16 gradient. VMUDH
    # puts the full product in accumulator high and middle slices.
    vmudh $v04,$v01,$v03.e0
    vmadh $v04,$v02,$v03.e1
    vsar $v04,COP2_ACC_HI
    vsar $v05,COP2_ACC_MD

    vmudh $v06,$v02,$v03.e2
    vmadh $v06,$v01,$v03.e3
    vsar $v06,COP2_ACC_HI
    vsar $v07,COP2_ACC_MD

    vmudh $v08,$v02,$v03.e4
    vsar $v08,COP2_ACC_HI
    vsar $v09,COP2_ACC_MD

    vmudl $v10,$v09,$v03.e5
    vmadm $v10,$v08,$v03.e5
    vsar $v10,COP2_ACC_MD
    vsar $v11,COP2_ACC_LO

    vmudh $v12,$v00,$v14.e0
    vsar $v12,COP2_ACC_HI
    vsar $v13,COP2_ACC_MD
    vsubc $v13,$v13,$v11
    vsub $v12,$v12,$v10

    # The first eight bytes of each vector are RGBA. The last
    # eight bytes are ST00 and form the immediately following block.
    sdv $v12,0,0,s3
    sdv $v04,0,8,s3
    sdv $v13,0,16,s3
    sdv $v05,0,24,s3
    sdv $v08,0,32,s3
    sdv $v06,0,40,s3
    sdv $v09,0,48,s3
    sdv $v07,0,56,s3
    sdv $v12,8,64,s3
    sdv $v04,8,72,s3
    sdv $v13,8,80,s3
    sdv $v05,8,88,s3
    sdv $v08,8,96,s3
    sdv $v06,8,104,s3
    sdv $v09,8,112,s3
    sdv $v07,8,120,s3
    move s4,s3
    li t0,DMA_SIZE(128,1)
    jal DMAOut
    move t1,zero

    addiu s5,s5,64
    sltu t0,s6,s5
    beqz t0,Triangle
    nop
    jr s7
    nop
