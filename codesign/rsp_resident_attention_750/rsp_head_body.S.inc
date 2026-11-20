/* Opt-in G3 fixed-point head command, staged into the original KV overlay.
 * All operands are 24-bit RDRAM physical addresses (RSP DMA word-aligned).
 * Head_Run runs K[0..127], K[128..255], fixed softmax, V[0..127],
 * V[128..255] under a single RSPQ command. Softmax_Run exposes rung A.
 * Descriptor offsets: K0,Q,raw,V0,wcodes,out0,out1,gain_vs,stats,n.
 * The producer prequantizes gain_q15[256], vs_q16[256] in one 1024B array.
 * Stats are three words {max(exp_q15*vs_q16),sum(exp_q15),shift}.
 */
Head_Run:
 li t0,%lo(KV_HEAD_RA)
 sw ra,0(t0)
 move s0,a0
 li s4,%lo(KV_HEAD_DESC)
 li t0,63
 move t1,zero
 jal DMAIn
 nop
 li t0,%lo(KV_HEAD_DESC)
 lw a0,0(t0)
 lw a1,4(t0)
 lw a2,8(t0)
 li a3,128
 jal KeyDot_Run
 nop
 li t0,%lo(KV_HEAD_DESC)
 lw a0,0(t0)
 addiu a0,8192
 lw a1,4(t0)
 lw a2,8(t0)
 addiu a2,512
 li a3,128
 jal KeyDot_Run
 nop
 jal .Lhead_do_softmax
 nop
 li t0,%lo(KV_HEAD_DESC)
 lw a0,12(t0)
 lw a1,16(t0)
 lw a2,20(t0)
 li a3,128
 jal ValueDot_Run
 nop
 li t0,%lo(KV_HEAD_DESC)
 lw a0,12(t0)
 addiu a0,8192
 lw a1,16(t0)
 addiu a1,256
 lw a2,24(t0)
 li a3,128
 jal ValueDot_Run
 nop
 li t0,%lo(KV_HEAD_RA)
 lw ra,0(t0)
 jr ra
 nop

Softmax_Run:
 li t0,%lo(KV_HEAD_RA)
 sw ra,0(t0)
 move s0,a0
 li s4,%lo(KV_HEAD_DESC)
 li t0,63
 move t1,zero
 jal DMAIn
 nop
 jal .Lhead_do_softmax
 nop
 li t0,%lo(KV_HEAD_RA)
 lw ra,0(t0)
 jr ra
 nop

/* Key raw layout is [8 x low16][8 x high16] for each 32B group.
 * Two rounded signed reductions, first dot/2048, then Q15 gain product;
 * VMULF is defined to round ties toward +inf (2*a*b+0x8000)>>16.
 * Q4 score is 16 * the returned signed16 result (logit Q8).
 * Arg: t1=position; return t2=Q4 score. */
.Lhead_score:
 srl t3,t1,3
 sll t3,t3,5
 andi t4,t1,7
 sll t4,t4,1
 addu t3,t3,t4
 addiu t3,KW0
 lhu t4,0(t3)
 lh t5,16(t3)
 sll t5,t5,16
 or t4,t4,t5
 addiu t4,t4,1024
 sra t4,t4,11
 sll t3,t1,1
 addiu t3,t3,KW1
 lhu t5,0(t3)
 mtc2 t4,$v00.e0
 mtc2 t5,$v01.e0
 vmulf $v02,$v00,$v01.e0
 nop
 nop
 nop
 mfc2 t2,$v02.e0
 jr ra
 nop

.Lhead_do_softmax:
 li t0,%lo(KV_HEAD_HELPRA)
 sw ra,0(t0)
 /* Two SP DMA inputs consume the existing 2x1KiB weight banks.
  * The first has raw KDots; the second has 256 gains + 256 value scales. */
 li t0,%lo(KV_HEAD_DESC)
 lw s0,8(t0)
 li s4,KW0
 li t0,1023
 move t1,zero
 jal DMAIn
 nop
 li t0,%lo(KV_HEAD_DESC)
 lw s0,28(t0)
 li s4,KW1
 li t0,1023
 move t1,zero
 jal DMAIn
 nop
 li t0,%lo(KV_HEAD_DESC)
 lw s1,36(t0)
 sltiu t0,s1,257
 beqz t0,.Lhead_reject
 nop
 beqz s1,.Lhead_reject
 nop
 move s5,zero
 li s2,-32768
.Lhead_max_loop:
 move t1,s5
 jal .Lhead_score
 nop
 slt t0,s2,t2
 beqz t0,.Lhead_max_keep
 nop
 move s2,t2
.Lhead_max_keep:
 addiu s5,s5,1
 sltu t0,s5,s1
 bnez t0,.Lhead_max_loop
 nop
 move s5,zero
 move s3,zero
 move s4,zero
.Lhead_exp_loop:
 move t1,s5
 jal .Lhead_score
 nop
 subu t3,s2,t2
 sltiu t0,t3,257
 beqz t0,.Lhead_exp_zero
 nop
 sll t3,t3,1
 li t4,%lo(KV_HEAD_EXP)
 addu t4,t4,t3
 lhu t5,0(t4)
 b .Lhead_exp_ready
 nop
.Lhead_exp_zero:
 move t5,zero
.Lhead_exp_ready:
 sll t3,s5,1
 addiu t4,t3,KW1
 sh t5,0(t4)
 addiu t4,t3,KW1
 addiu t4,t4,512
 lhu t6,0(t4)
 /* VMUDN: unsigned VS Q16 × signed exp Q15, 32b in ACCM:ACCL. */
 mtc2 t6,$v00.e0
 mtc2 t5,$v01.e0
 vmudn $v02,$v00,$v01.e0
 nop
 nop
 nop
 vsar $v03,COP2_ACC_LO
 vsar $v04,COP2_ACC_MD
 nop
 nop
 nop
 mfc2 t7,$v03.e0
 mfc2 t8,$v04.e0
 andi t7,t7,65535
 sll t8,t8,16
 or t7,t7,t8
 /* Reuse the original 1024B raw-dot bank for 256 full32 exp*VS. */
 srl t3,s5,3
 sll t3,t3,5
 andi t4,s5,7
 sll t4,t4,1
 addu t3,t3,t4
 addiu t3,t3,KW0
 sh t7,0(t3)
 srl t8,t7,16
 sh t8,16(t3)
 addu s3,s3,t5
 sltu t0,s4,t7
 beqz t0,.Lhead_exp_keep
 nop
 move s4,t7
.Lhead_exp_keep:
 addiu s5,s5,1
 sltu t0,s5,s1
 bnez t0,.Lhead_exp_loop
 nop
 beqz s4,.Lhead_reject
 nop
 /* Normalization denominator to 15 bits: shift and round maxp. */
 move t0,s4
 move s6,zero
.Lhead_norm_bits:
 sltiu t1,t0,32768
 bnez t1,.Lhead_norm_ready
 nop
 srl t0,t0,1
 addiu s6,s6,1
 b .Lhead_norm_bits
 nop
.Lhead_norm_ready:
 beqz s6,.Lhead_norm_nohalf
 nop
 li t0,1
 addiu t1,s6,-1
 sllv t0,t0,t1
 b .Lhead_norm_withhalf
 nop
.Lhead_norm_nohalf:
 move t0,zero
.Lhead_norm_withhalf:
 move k0,t0
 addu t1,s4,k0
 srlv s7,t1,s6
 sltiu t1,s7,32768
 bnez t1,.Lhead_norm_legal
 nop
 addiu s6,s6,1
 li k0,1
 addiu t1,s6,-1
 sllv k0,k0,t1
 addu t1,s4,k0
 srlv s7,t1,s6
.Lhead_norm_legal:
 move s5,zero
.Lhead_ratio_loop:
 sltu t0,s5,s1
 beqz t0,.Lhead_tail_zero
 nop
 srl t3,s5,3
 sll t3,t3,5
 andi t4,s5,7
 sll t4,t4,1
 addu t3,t3,t4
 addiu t3,t3,KW0
 lhu t4,0(t3)
 lhu t5,16(t3)
 sll t5,t5,16
 or t4,t4,t5
 addu t4,t4,k0
 srlv t7,t4,s6
 /* A common power-of-two scale eliminates the per-position division;
  * normalizing by sum is one scalar operation after RSP completion. */
 sltiu t9,t7,32768
 bnez t9,.Lhead_ratio_clamped
 nop
 li t7,32767
 b .Lhead_ratio_clamped
 nop
.Lhead_tail_zero:
 move t7,zero
.Lhead_ratio_clamped:
 sll t0,s5,1
 addiu t0,t0,KO
 sh t7,0(t0)
 addiu s5,s5,1
 sltiu t0,s5,256
 bnez t0,.Lhead_ratio_loop
 nop
 /* Publish maxp, sum, and integer shift. The CPU computes only the
  * final scalar output_scale after the complete head. */
 li t0,%lo(KV_HEAD_DESC)
 sw s4,48(t0)
 sw s3,52(t0)
 sw s6,56(t0)
 sw zero,60(t0)
 lw s0,32(t0)
 addiu s4,t0,48
 li t0,15
 move t1,zero
 jal DMAOut
 nop
 li t0,%lo(KV_HEAD_DESC)
 lw s0,16(t0)
 li s4,KO
 li t0,511
 move t1,zero
 jal DMAOut
 nop
 li t0,%lo(KV_HEAD_HELPRA)
 lw ra,0(t0)
 jr ra
 nop
.Lhead_reject:
 /* Sentinel stats: CPU must reject head/ROM, not consume stale values. */
 li t0,%lo(KV_HEAD_DESC)
 sw zero,48(t0)
 sw zero,52(t0)
 sw zero,56(t0)
 sw zero,60(t0)
 lw s0,32(t0)
 addiu s4,t0,48
 li t0,15
 move t1,zero
 jal DMAOut
 nop
 li t0,%lo(KV_HEAD_HELPRA)
 lw ra,0(t0)
 jr ra
 nop
