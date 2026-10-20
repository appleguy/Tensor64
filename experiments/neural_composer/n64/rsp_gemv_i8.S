#include <rsp_queue.inc>
/* Real RSP vector INT8 GEMV tile, 8 outputs x 64 inputs.
 * On the wire weights/input are signed int8 logically; CPU sign-extends
 * to i16 (BE native) for the vector RSP arithmetic. The 48-bit accumulator
 * holds sum (i16*i16)<<16. VSAR MD/HI provide exact signed32 dot.
 * This is a correctness primitive, NOT a full GRU or packed-int8 fastpath.
 * Contract: 64x8 signed i8 weights, 64 signed i8 x, full i32 output.
 */
#define NC_X (%lo(NC_XBUF))
#define NC_W (%lo(NC_WBUF))
#define NC_O (%lo(NC_OBUF))

.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
#if NC_DIAG_SMALL_COMMAND
 RSPQ_DefineCommand NeuralComposerGemv_Run, 4
#else
 RSPQ_DefineCommand NeuralComposerGemv_Run, 12
#endif
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState

.bss
.align 4
NC_XBUF: .space 128
NC_WBUF: .space 1024
NC_OBUF: .space 32

.text
NeuralComposerGemv_Run:
 move s7, ra
#if NC_KERNEL_STAGE == 1
 /* Guest diagnostic: mark own DMEM output at NC_OBUF=0x6b0.
  * This stage has no input/output DMA and no vector computation. */
 li t0, 0x4e433031
 li t1, NC_O
 sw t0, 0(t1)
 jr s7
 nop
#else
 move s5, a2
 /* DMA 64x int16 activation, 128 bytes. */
 move s0, a0
 li s4, NC_X
 li t0, DMA_SIZE(128, 1)
 move t1, zero
 jal DMAIn
 nop
 /* DMA 64x 8x int16 transposed weights, 1024 bytes. */
 move s0, a1
 li s4, NC_W
 li t0, DMA_SIZE(1024, 1)
 move t1, zero
 jal DMAIn
 nop
 li t2, NC_X
 li t3, NC_W
 li t4, 64
 vxor $v00, $v00, $v00
 vmudh $v23, $v00, $v00
NC_Dot_Loop:
 lh t5, 0(t2)
 mtc2 t5, $v21.e0
 lqv $v20, 0, 0, t3
 /* RSP vector-load/use hazard: allow >=3 instruction slots. */
 nop
 nop
 nop
 vmadh $v23, $v20, $v21.e0
 addiu t2, t2, 2
 addiu t3, t3, 16
 addiu t4, t4, -1
 bnez t4, NC_Dot_Loop
 nop
 vsar $v24, COP2_ACC_MD
 vsar $v25, COP2_ACC_HI
 li t6, NC_O
 sqv $v24, 0, 0, t6
 sqv $v25, 0, 16, t6
 move s0, s5
 move s4, t6
 li t0, DMA_SIZE(32, 1)
 move t1, zero
 jal DMAOut
 nop
 jr s7
 nop

#endif
