#include <rsp_queue.inc>
/* V31 neural first layer: exact int32 sum_j in[j]*w1[j][h] for 256 cells.
 * Design: V30_RSP_DUAL_ISSUE_PLAN.md "V31 neural-on-RSP DMEM overlay".
 * RDRAM in : w1 int16 18x40 (1440 B) then 256 cells x 24 int16 (j padded).
 * RDRAM out: per cell 40 big-endian int32 accumulators (160 B), stored as
 *            five blocks of 8 words [HI0,MD0]..[HI7,MD7]; the int32 value is
 *            (HI<<16)|MD. vmudh/vmadh keep the sum <<16 in the 48-bit
 *            accumulator, max |sum| 74,905,362 < 2^31, so HI/MD are exact.
 *            ssv stores each halfword in big-endian order directly in the
 *            CPU apply layout (16 SU slots/block; RSP still far under the
 *            running CPU teacher window).
 * Lane = hidden neuron; vector element broadcast of the input scalar.
 * SGI RSP Programmer's Guide rev. 1.0 pp. 39-45 (in-order issue, VU hazards).
 * DMEM: W 1440 + IN[2] 768 + OUT 1280 = 3488 B BSS + 552 B RSPQ
 * data + 8 B alignment pad = 4048/4096 B high-water (48 B free).
 * The next 8-cell input DMA runs asynchronously while the VU consumes the
 * current buffer. The synchronous output DMA drains both queued transfers
 * before the input buffers are swapped, so no input/output race is possible.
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
LN_IN2: .space 384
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
    li s3,%lo(LN_IN)
    li a3,%lo(LN_IN2)
    li s4,%lo(LN_IN)
    li t0,DMA_SIZE(384,1)
    move t1,zero
    jal DMAIn                 # First batch must be resident before compute.
    nop
    addiu s0,s0,384
    li s6,32
LN_Batch:
    beq s6,1,LN_LastBatch
    nop
    move s4,a3
    li t0,DMA_SIZE(384,1)
    move t1,zero
    jal DMAInAsync            # Prefetch next batch during current VU work.
    nop
    addiu s0,s0,384
LN_LastBatch:
    move t3,s3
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
    ssv $v10,0,0,t4
    ssv $v11,0,2,t4
    ssv $v10,2,4,t4
    ssv $v11,2,6,t4
    ssv $v10,4,8,t4
    ssv $v11,4,10,t4
    ssv $v10,6,12,t4
    ssv $v11,6,14,t4
    ssv $v10,8,16,t4
    ssv $v11,8,18,t4
    ssv $v10,10,20,t4
    ssv $v11,10,22,t4
    ssv $v10,12,24,t4
    ssv $v11,12,26,t4
    ssv $v10,14,28,t4
    ssv $v11,14,30,t4
    addiu t4,t4,32
    addiu t5,t5,16
    addiu s2,s2,-1
    bnez s2,LN_Block
    nop
    addiu t3,t3,48
    addiu s1,s1,-1
    bnez s1,LN_Cell
    nop
    move a2,s0
    move s0,s5
    li s4,%lo(LN_OUT)
    li t0,DMA_SIZE(1280,1)
    move t1,zero
    jal DMAOut                # Also drains any prefetched input before swap.
    nop
    addiu s5,s5,1280
    move s0,a2
    move a2,s3
    move s3,a3
    move a3,a2
    addiu s6,s6,-1
    bnez s6,LN_Batch
    nop
    jr s7
    nop
