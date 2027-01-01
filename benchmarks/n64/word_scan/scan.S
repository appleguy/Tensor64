/* Full scan. Arithmetic and wire format in README.md. No CPU partial reductions.
 * DMEM f80 command, fa0 persistent top two, fb0 interval state.
 * s0 next packet, s1 bank, s2 next ID, s3 exclusive end.
 * s4..s7, gp, fp, sp, k0, k1 preserved by arithmetic and DMA helpers. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.balign 8
.globl _start
_start:
    ctc2 zero,$0
    lw s0,0xf80(zero)
    lw s2,0xf84(zero)
    lw s3,0xf88(zero)
    move s1,zero
    bnez s2,resume
    addu s3,s3,s2
    lui t0,0x8080
    addiu t1,zero,-1
    sw t0,0xfa0(zero)
    sw t1,0xfa4(zero)
    sw t0,0xfa8(zero)
    sw t1,0xfac(zero)
    lui t0,0x8000
    sw t0,0xfb0(zero)
    sw t0,0xfb4(zero)
    sw zero,0xfb8(zero)
resume:
    li t1,ROWS
    sltu t0,t1,s3
    bnez t0,bad
    sltu t0,s2,s3
    beqz t0,bad
    nop
#if Q8
#define PACK (34*CHUNK)
#define ALT 0x340
#define STEP 1
#else
#define PACK 1680
#define ALT 0x690
#define STEP 8
#endif
    mtc0 zero,COP0_DMA_SPADDR
    mtc0 s0,COP0_DMA_RAMADDR
    ori t0,zero,PACK-1
    mtc0 t0,COP0_DMA_READ
#if Q8
    lw k1,0xf94(zero)
    vxor $v27,$v27,$v27
    vnor $v28,$v27,$v27
    addiu t1,k1,-1
    sltiu t1,t1,30
    beqz t1,bad
    nop
#if NARROW
    sltiu t0,k1,5
    bnez t0,bad
    sll t0,k1,10
    addiu t1,t0,-3072
    mtc2 t1,$v30.e0
    addiu t1,t0,-2048
    mtc2 t1,$v30.e1
    addiu t1,t0,-1024
    mtc2 t1,$v30.e2
    mtc2 t0,$v30.e3
    addiu t1,t0,-4096
    mtc2 t1,$v30.e4
    addiu t1,t0,1024
    mtc2 t1,$v30.e5
    ori t1,zero,1023
    mtc2 t1,$v30.e6
    ori t1,zero,1024
    mtc2 t1,$v30.e7
    ori t1,zero,1
    mtc2 t1,$v31.e0
    ori t1,zero,2
    mtc2 t1,$v31.e1
    ori t1,zero,4
    mtc2 t1,$v31.e2
    ori t1,zero,8
    mtc2 t1,$v31.e3
    ori t1,zero,16
    mtc2 t1,$v31.e4
    ori t1,zero,64
    mtc2 t1,$v31.e5
    vor $v29,$v27,$v31.e1
    vor $v21,$v27,$v31.e3
    vor $v22,$v27,$v31.e4
#endif
#if CHUNK == GROUPS
    lw t0,0xf8c(zero)
    ori t1,zero,0x680
    mtc0 t1,COP0_DMA_SPADDR
    mtc0 t0,COP0_DMA_RAMADDR
    ori t1,zero,64*CHUNK-1
    mtc0 t1,COP0_DMA_READ
#endif
#else
    lw k1,0xf98(zero)
#if SLABS <= 2
    lw t0,0xf8c(zero)
    ori t1,zero,0xd20
    mtc0 t1,COP0_DMA_SPADDR
    mtc0 t0,COP0_DMA_RAMADDR
    ori t1,zero,304*SLABS-1
    mtc0 t1,COP0_DMA_READ
#endif
/* Q6_CONSTANTS */
#endif
row:
#if Q8
    vxor $v26,$v26,$v26
    vxor $v24,$v24,$v24
    vxor $v25,$v25,$v25
    move gp,zero
    lw s4,0xf8c(zero)
    addiu s5,zero,GROUPS/CHUNK
    move fp,s0
#else
    vxor $v31,$v31,$v31
    ori t0,zero,0xfc0
    lw s4,0xf8c(zero)
    addiu s5,zero,SLABS
    addiu k0,s0,PACK
    sw k0,0xfbc(zero)
#if SLABS <= 2
    ori s4,zero,0xd20
#endif
    sqv $v31,0,0,t0
    sqv $v31,0,16,t0
#endif
block:
#if (!Q8 && SLABS>2) || (Q8 && CHUNK!=GROUPS)
#if !Q8
    ori t0,zero,0xd20
#define XBYTES 304
#else
    ori t0,zero,0x680
#define XBYTES (64*CHUNK)
#endif
    mtc0 t0,COP0_DMA_SPADDR
    mtc0 s4,COP0_DMA_RAMADDR
    ori t0,zero,XBYTES-1
    mtc0 t0,COP0_DMA_READ
    addiu s4,s4,XBYTES
#endif
    jal join
    addiu s5,s5,-1
#if !Q8
    /* Optional existing slab-major band stride, bytes between slabs.
     * Zero selects a contiguous stream of complete eight-row tiles. */
    beqz k1,advance
    addiu s0,s0,PACK
    bnez s5,stride
    addiu t1,s0,-PACK
    b advance
    lw s0,0xfbc(zero)
stride:
    addu s0,t1,k1
advance:
#else
    addiu s0,s0,PACK
#endif
    addiu t0,s2,STEP
    sltu t0,t0,s3
    or t0,t0,s5
    beqz t0,last
    xori t1,s1,ALT
    mtc0 t1,COP0_DMA_SPADDR
    mtc0 s0,COP0_DMA_RAMADDR
    ori t1,zero,PACK-1
    mtc0 t1,COP0_DMA_READ
last:
#if Q8
    ori t0,zero,0x680
    addiu t1,s1,2
    addiu t2,t0,64*CHUNK
#if NARROW
/* NARROW */
#else
    /* x16 x LPV weights, four products per lane. Half exponent arithmetic
     * in scalar slots, zero/subnormal scale on the cold path. */
.balign 8
group:
    lbu t3,-1(t1)
    lbu t4,-2(t1)
    lqv $v00,0,0,t0
    lqv $v01,0,16,t0
    sll t3,t3,8
    lpv $v04,0,0,t1
    or t3,t3,t4
    lpv $v05,0,8,t1
    andi t4,t3,0x7fff
    lpv $v06,0,16,t1
    vmulf $v08,$v04,$v00
    srl t4,t4,10
    vmacf $v08,$v05,$v01
    lqv $v02,0,32,t0
    lqv $v03,0,48,t0
    lpv $v07,0,24,t1
    andi t5,t3,1023
    sll t3,t3,16
    sltu t6,k1,t4
    vmacf $v08,$v06,$v02
    bnez t6,bad
    vmacf $v08,$v07,$v03
    beqz t4,tiny
    sra t3,t3,31
    ori t5,t5,1024
magnitude:
    subu t4,k1,t4
    sll t5,t5,5
    srlv t5,t5,t4
    addiu t5,t5,1
    srl t5,t5,1
    addu gp,gp,t5
    xor t5,t5,t3
    subu t5,t5,t3
    mtc2 t5,$v09.e0
    addiu t0,t0,64
    addiu t1,t1,34
    nop
    vmulf $v11,$v08,$v09.e0
    nop
    nop
    nop
    vlt $v13,$v11,$v27
    vmrg $v14,$v28,$v27
    vaddc $v24,$v24,$v11
    bne t0,t2,group
    vadd $v25,$v25,$v14
#endif
    bnez s5,block
    xori s1,s1,ALT
    vadd $v26,$v26,$v26.q1
    vaddc $v24,$v24,$v24.q1
    vadd $v25,$v25,$v25.q1
    lw t6,0xfb4(zero)
    vadd $v26,$v26,$v26.h2
    vaddc $v24,$v24,$v24.h2
    vadd $v25,$v25,$v25.h2
    lw t7,0xfb0(zero)
#if NARROW
    mfc2 gp,$v26.e0
#else
    srl gp,gp,10
#endif
    vaddc $v24,$v24,$v24.e4
    vadd $v25,$v25,$v25.e4
#if GROUPS > 256
    sll gp,gp,1
#endif
#if NARROW
#if GROUPS > 256
    addiu gp,gp,3*GROUPS+1
#else
    addiu gp,gp,2*GROUPS+1
#endif
#else
    addiu gp,gp,9*GROUPS+1
#endif
    mfc2 t4,$v24.e0
    mfc2 t3,$v25.e0
    andi t4,t4,65535
    sll t3,t3,16
    or t3,t3,t4
    /* Second greatest lower bound certifies a strict loss. */
check_interval:
    addu t4,t3,gp
    slt t5,t4,t6
    bnez t5,next
    subu t4,t3,gp
    slt t5,t7,t4
    bnez t5,leader
    slt t5,t6,t4
    beqz t5,exact
    nop
    b exact
    sw t4,0xfb4(zero)
leader:
    sw t4,0xfb0(zero)
    sw t7,0xfb4(zero)
exact:
    lw t0,0xfb8(zero)
    lw s4,0xf90(zero)
    addiu s5,zero,GROUPS
    addiu t0,t0,1
    sw t0,0xfb8(zero)
    move gp,zero
#if CHUNK == GROUPS
    xori s6,s1,ALT
#else
    /* Re-read into the consumed bank only. */
    xori s6,s1,ALT
refill:
    jal join
    nop
    mtc0 s6,COP0_DMA_SPADDR
    mtc0 fp,COP0_DMA_RAMADDR
    ori t0,zero,PACK-1
    mtc0 t0,COP0_DMA_READ
    addiu fp,fp,PACK
    addiu sp,zero,CHUNK
#endif
precise:
    jal join
    ori t0,zero,0xc80
    mtc0 t0,COP0_DMA_SPADDR
    mtc0 s4,COP0_DMA_RAMADDR
    ori t1,zero,127
    mtc0 t1,COP0_DMA_READ
    lbu t2,1(s6)
    lbu t3,0(s6)
    addiu s6,s6,2
    sll t2,t2,8
    jal half
    or a0,t2,t3
    sw v0,0xd10(zero)
    sw zero,0xd00(zero)
    sw zero,0xd04(zero)
    sw zero,0xd08(zero)
    sw zero,0xd0c(zero)
    jal join
    ori s7,zero,0xc80
dot:
    lbu t0,0(s6)
    lw a1,0(s7)
    addiu s6,s6,1
    sll t0,t0,1
    lhu t0,0xd80(t0)
    nop
    jal multiply
    sll a0,t0,16
    andi k0,s7,15
    lw a1,0xd00(k0)
    jal plus
    move a0,v0
    addiu s7,s7,4
    slti t0,s7,0xd00
    bnez t0,dot
    sw v0,0xd00(k0)
    lw a0,0xd00(zero)
    lw a1,0xd04(zero)
    jal plus
    addiu s4,s4,128
    lw a0,0xd08(zero)
    lw a1,0xd0c(zero)
    jal plus
    move k0,v0
    move a0,k0
    jal plus
    move a1,v0
    lw a1,0xd10(zero)
    jal multiply
    move a0,v0
    move a1,gp
    jal plus
    move a0,v0
    addiu s5,s5,-1
    move gp,v0
#if CHUNK != GROUPS
    addiu sp,sp,-1
    beqz s5,submit
    xori t1,s1,ALT
    bnez sp,precise
    nop
    b refill
    move s6,t1
#endif
    bnez s5,precise
    nop
submit:
    jal offer
    move a0,gp
next:
    addiu s2,s2,1
    bne s2,s3,row
    nop
    b done
    nop
#if !NARROW
tiny:
    b magnitude
    ori t4,zero,1
#endif
#else
#if SLABS <= 2
    move s6,s4
    addiu s4,s4,304
#else
    ori s6,zero,0xd20
#endif
    move fp,s2
    move sp,s3
    move s2,s1
    jal pipeline_tile
    ori s3,zero,0xfe0
    move s2,fp
    move s3,sp
    move s7,zero
lane:
    addu t0,s1,s7
    lhu a0,1664(t0)
    jal half
    nop
    lw a1,288(s6)
    jal multiply
    move a0,v0
    lhu t0,0xfe0(s7)
    lhu t1,0xff0(s7)
    move k0,v0
    sll t0,t0,16
    jal from_int
    or a0,t0,t1
    move a0,v0
    jal multiply
    move a1,k0
    sll gp,s7,1
    lw a1,0xfc0(gp)
    jal plus
    move a0,v0
    sw v0,0xfc0(gp)
    bnez s5,skip
    nop
    jal offer
    move a0,v0
    addiu s2,s2,1
    beq s2,s3,done
    nop
skip:
    addiu s7,s7,2
    sltiu t0,s7,16
    bnez t0,lane
    nop
    bnez s5,block
    xori s1,s1,ALT
    b row
    nop
#endif
done:
    jal join
    ori t0,zero,1
    sw t0,0xf9c(zero)
    break
    nop
bad:
    jal join
    addiu t0,zero,-1
    sw t0,0xf9c(zero)
    break
    nop
join:
    mfc0 t9,COP0_DMA_BUSY
    nop
    bnez t9,join
    nop
    jr ra
    nop

/* Like head.S, compare signed magnitude keys, strictly in ID order.
 * Keys persist between consecutive commands. Undo the mapping at readout. */
offer:
    lw t0,0xfa8(zero)
    lw t1,0xfa0(zero)
    sra t2,a0,31
    sll t3,a0,1
    srl t3,t3,1
    xor t3,t3,t2
    subu t3,t3,t2
    slt t4,t0,t3
    beqz t4,return
    slt t5,t1,t3
    beqz t5,second
    lw t6,0xfa4(zero)
    sw t3,0xfa0(zero)
    sw s2,0xfa4(zero)
    sw t1,0xfa8(zero)
    jr ra
    sw t6,0xfac(zero)
second:
    sw t3,0xfa8(zero)
    jr ra
    sw s2,0xfac(zero)
return:
    jr ra
    nop

/* Finite IEEE binary32, roundTiesToEven. Helpers preserve s*, gp, fp,
 * k0, k1, sp, v10..v31. Sign t0, biased exponent t1, significand t2
 * with leading one at bit 30 and seven guard/round/sticky bits. */
half:
    andi t2,a0,1023
    andi t0,a0,32768
    sll t0,t0,16
    andi t1,a0,0x7c00
    beqz t1,denorm
    srl t1,t1,10
    addiu t1,t1,112
    sll t1,t1,23
    sll t2,t2,13
    or v0,t1,t2
    jr ra
    or v0,v0,t0
denorm:
    addiu t1,zero,113
    b normalize
    sll t2,t2,20
#if !Q8
from_int:
    sra t0,a0,31
    xor t2,a0,t0
    subu t2,t2,t0
    sll t0,t0,31
    addiu t1,zero,157
#endif
normalize:
    beqz t2,fp_zero
    lui t3,0x4000
    lui t4,0x0040
shift8:
    sltu t5,t2,t4
    beqz t5,shift1
    nop
    sll t2,t2,8
    b shift8
    addiu t1,t1,-8
shift1:
    sltu t5,t2,t3
    beqz t5,rounded
    nop
    sll t2,t2,1
    b shift1
    addiu t1,t1,-1
rounded:
    srl t3,t2,7
    andi t3,t3,1
    addiu t2,t2,63
    addu t2,t2,t3
    srl t2,t2,7
    addiu t1,t1,-1
    sll t1,t1,23
    addu v0,t1,t2
    jr ra
    or v0,v0,t0
fp_zero:
    jr ra
    move v0,zero

multiply:
    sll t3,a0,1
    sll t4,a1,1
    beqz t3,fp_zero
    xor t0,a0,a1
    beqz t4,fp_zero
    lui t5,0x8000
    and t0,t0,t5
    mtc2 a0,$v00.e0
    mtc2 a1,$v01.e0
    srl t6,a0,16
    srl t7,a1,16
    andi t6,t6,127
    andi t7,t7,127
    vmudn $v02,$v00,$v01
    ori t6,t6,128
    ori t7,t7,128
    mtc2 t6,$v03.e0
    mtc2 t7,$v04.e0
    srl t3,t3,24
    srl t4,t4,24
    vmudl $v05,$v00,$v01
    addu t1,t3,t4
    vmadm $v05,$v03,$v01
    addiu t1,t1,-127
    vmadn $v05,$v00,$v04
    mfc2 t6,$v02.e0
    vmadh $v05,$v03,$v04
    vsar $v06,COP2_ACC_MD
    vsar $v07,COP2_ACC_LO
    sltu t6,zero,t6
    nop
    mfc2 t2,$v06.e0
    mfc2 t7,$v07.e0
    sll t2,t2,16
    andi t7,t7,65535
    or t2,t2,t7
    bgez t2,sticky
    andi t3,t2,1
    or t6,t6,t3
    srl t2,t2,1
    addiu t1,t1,1
sticky:
    b rounded
    or t2,t2,t6

plus:
    sll t3,a0,1
    sll t4,a1,1
    sltu t5,t3,t4
    beqz t5,ordered
    xor t6,a0,a1
    move t5,t3
    move t3,t4
    move t4,t5
    move a0,a1
ordered:
    beqz t4,unchanged
    srl t1,t3,24
    srl t5,t4,24
    subu t5,t1,t5
    sltiu t7,t5,26
    beqz t7,unchanged
    lui t0,0x8000
    and t0,t0,a0
    lui t7,0x4000
    addiu t8,t7,-1
    sll t2,t3,6
    sll t4,t4,6
    and t2,t2,t8
    and t4,t4,t8
    or t2,t2,t7
    or t4,t4,t7
    srlv t3,t4,t5
    sllv t8,t3,t5
    sltu t8,t8,t4
    or t3,t3,t8
    bltz t6,minus
    nop
    addu t2,t2,t3
    bgez t2,rounded
    andi t8,t2,1
    srl t2,t2,1
    or t2,t2,t8
    b rounded
    addiu t1,t1,1
minus:
    b normalize
    subu t2,t2,t3
unchanged:
    jr ra
    move v0,a0
.balign 8
