#include <rsp_queue.inc>
/* Exact integer-only tails of the G3 CPU stages. This is deliberately NOT
 * FP32 SwiGLU, RMSNorm, or dynamic activation quantization. Those operations
 * must remain on the VR4300 to retain bit-for-bit numerics.
 * ExpertUnpack: 640 x split (mid16,hi16) -> signed i32, two 320-row DMAs.
 * QuantSums: 512 already-quantized i16 -> eight signed i32 group sums.
 * Both use scratch-only DMEM; Ares executes the actual linked instructions.
 */
#define INBUF (%lo(KSCRATCH))
#define OUTBUF (%lo(KSCRATCH)+0x500)
#define SUMBUF (%lo(KSCRATCH)+0x400)
.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand ExpertUnpack_Run,12
 RSPQ_DefineCommand QuantSums_Run,12
 RSPQ_DefineCommand NoDma_Run,12
RSPQ_EndOverlayHeader
RSPQ_BeginSavedState
 .align 4
KSCRATCH: .ds.b 0xA00
RSPQ_EndSavedState
.text
ExpertUnpack_Run:
 move s7,ra
 move s5,a0
 move s2,a1
 li s6,2
.Lexpert_chunk:
 move s0,s5
 li s4,INBUF
 li t0,1279
 move t1,zero
 jal DMAIn
 nop
 li t8,INBUF
 li t9,OUTBUF
 li t7,40
.Lexpert_group:
 lhu t0,0(t8)
 lhu t1,16(t8)
 sll t1,t1,16
 or t0,t0,t1
 sw t0,0(t9)
 lhu t0,2(t8)
 lhu t1,18(t8)
 sll t1,t1,16
 or t0,t0,t1
 sw t0,4(t9)
 lhu t0,4(t8)
 lhu t1,20(t8)
 sll t1,t1,16
 or t0,t0,t1
 sw t0,8(t9)
 lhu t0,6(t8)
 lhu t1,22(t8)
 sll t1,t1,16
 or t0,t0,t1
 sw t0,12(t9)
 lhu t0,8(t8)
 lhu t1,24(t8)
 sll t1,t1,16
 or t0,t0,t1
 sw t0,16(t9)
 lhu t0,10(t8)
 lhu t1,26(t8)
 sll t1,t1,16
 or t0,t0,t1
 sw t0,20(t9)
 lhu t0,12(t8)
 lhu t1,28(t8)
 sll t1,t1,16
 or t0,t0,t1
 sw t0,24(t9)
 lhu t0,14(t8)
 lhu t1,30(t8)
 sll t1,t1,16
 or t0,t0,t1
 sw t0,28(t9)
 addiu t8,32
 addiu t9,32
 addiu t7,-1
 bnez t7,.Lexpert_group
 nop
 move s0,s2
 li s4,OUTBUF
 li t0,1279
 move t1,zero
 jal DMAOut
 nop
 addiu s5,1280
 addiu s2,1280
 addiu s6,-1
 bnez s6,.Lexpert_chunk
 nop
 move ra,s7
 jr ra
 nop
QuantSums_Run:
 move s7,ra
 move s0,a0
 move s2,a1
 li s4,INBUF
 li t0,1023
 move t1,zero
 jal DMAIn
 nop
 li t8,INBUF
 li t9,SUMBUF
 li t7,8
.Lquant_group:
 move t6,zero
 li t5,64
.Lquant_element:
 lh t0,0(t8)
 addu t6,t6,t0
 addiu t8,2
 addiu t5,-1
 bnez t5,.Lquant_element
 nop
 sw t6,0(t9)
 addiu t9,4
 addiu t7,-1
 bnez t7,.Lquant_group
 nop
 move s0,s2
 li s4,SUMBUF
 li t0,31
 move t1,zero
 jal DMAOut
 nop
 move ra,s7
 jr ra
 nop

NoDma_Run:
 jr ra
 nop
