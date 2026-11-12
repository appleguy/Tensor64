#include <rsp_queue.inc>
/* V31 neural first layer: exact int32 sum_j in[j]*w1[j][h] for 256 cells.
 * Design: V30_RSP_DUAL_ISSUE_PLAN.md "V31 neural-on-RSP DMEM overlay".
 * RDRAM in : w1 int16 18x40 (1440 B) then 256 cells x 24 int16 (j padded).
 * RDRAM out: per cell 5 blocks x [HI 8xi16][MD 8xi16] (160 B); the int32
 *            is (HI<<16)|MD. vmudh/vmadh keep the sum <<16 in the 48-bit
 *            accumulator, max |sum| 74,905,362 < 2^31, so HI/MD are exact.
 * Lane = hidden neuron; vector element broadcast of the input scalar.
 * SGI RSP Programmer's Guide rev. 1.0 pp. 39-45 (in-order issue, VU hazards).
 * DMEM: W 1440 + IN 384 + OUT 1280 = 3104 B + RSPQ overlay data.
 */
.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
RSPQ_DefineCommand LifeNeuralL1_Run, 8
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState
.bss
.align 4
LN_W:   .space 1440
LN_IN:  .space 384
LN_OUT: .space 1280

.text
LifeNeuralL1_Run:
    move s7,ra
    move s5,a1
    move s0,a0
    li s4,%lo(LN_W)
    li t0,DMA_SIZE(1440,1)
    move t1,zero
    jal DMAIn
    nop
    addiu s0,s0,1440
    li s6,32
LN_Batch:
    li s4,%lo(LN_IN)
    li t0,DMA_SIZE(384,1)
    move t1,zero
    jal DMAIn
    nop
    addiu s0,s0,384
    li t3,%lo(LN_IN)
    li t4,%lo(LN_OUT)
    li s1,8
LN_Cell:
    lqv $v01,0,0,t3
    lqv $v02,0,16,t3
    lqv $v03,0,32,t3
    li t5,%lo(LN_W)
    li s2,5
LN_Block:
    addiu t6,t5,960
    lqv $v04,0,0,t5
    vmudh $v10,$v04,$v01.e0
    lqv $v05,0,80,t5
    vmadh $v10,$v05,$v01.e1
    lqv $v04,0,160,t5
    vmadh $v10,$v04,$v01.e2
    lqv $v05,0,240,t5
    vmadh $v10,$v05,$v01.e3
    lqv $v04,0,320,t5
    vmadh $v10,$v04,$v01.e4
    lqv $v05,0,400,t5
    vmadh $v10,$v05,$v01.e5
    lqv $v04,0,480,t5
    vmadh $v10,$v04,$v01.e6
    lqv $v05,0,560,t5
    vmadh $v10,$v05,$v01.e7
    lqv $v04,0,640,t5
    vmadh $v10,$v04,$v02.e0
    lqv $v05,0,720,t5
    vmadh $v10,$v05,$v02.e1
    lqv $v04,0,800,t5
    vmadh $v10,$v04,$v02.e2
    lqv $v05,0,880,t5
    vmadh $v10,$v05,$v02.e3
    lqv $v04,0,960,t5
    vmadh $v10,$v04,$v02.e4
    lqv $v05,0,80,t6
    vmadh $v10,$v05,$v02.e5
    lqv $v04,0,160,t6
    vmadh $v10,$v04,$v02.e6
    lqv $v05,0,240,t6
    vmadh $v10,$v05,$v02.e7
    lqv $v04,0,320,t6
    vmadh $v10,$v04,$v03.e0
    lqv $v05,0,400,t6
    vmadh $v10,$v05,$v03.e1
    vsar $v10,COP2_ACC_HI
    vsar $v11,COP2_ACC_MD
    sqv $v10,0,0,t4
    sqv $v11,0,16,t4
    addiu t4,t4,32
    addiu t5,t5,16
    addiu s2,s2,-1
    bnez s2,LN_Block
    nop
    addiu t3,t3,48
    addiu s1,s1,-1
    bnez s1,LN_Cell
    nop
    move s3,s0
    move s0,s5
    li s4,%lo(LN_OUT)
    li t0,DMA_SIZE(1280,1)
    move t1,zero
    jal DMAOut
    nop
    addiu s5,s5,1280
    move s0,s3
    addiu s6,s6,-1
    bnez s6,LN_Batch
    nop
    jr s7
    nop
