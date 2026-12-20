#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
.macro drain
1:
    mfc0 t0,$4
    andi t0,t0,12
    bnez t0,1b
    nop
.endm
.macro dma dst,src,n,dir
    mtc0 \dst,$0
    mtc0 \src,$1
    ori t0,zero,\n
    mtc0 t0,\dir
.endm
_start:
#include "pair.inc"
.globl Matrix
Matrix:
    lw t1,4000(zero)   /* source activation address */
    lw s1,4004(zero)   /* matrix A stripes */
    lw s2,4008(zero)   /* matrix B, D only */
    lw s3,4012(zero)   /* 3 planes of int16 per stripe */
    lw s4,4016(zero)   /* stripe count */
    lw gp,4020(zero)   /* groups per stripe (2 for paired D) */
    lw s6,4024(zero)   /* 0 normal, 1 first D pair, 2 subsequent D pair */
    ori s0,zero,2080
    sll t2,gp,7
    addiu t2,t2,-1
    mtc0 s0,$0
    mtc0 t1,$1
    mtc0 t2,$2
    move s5,zero
    dma s5,s1,1031,$2
    addiu s1,s1,1032
    ori a1,zero,3424
    ori a2,zero,3808
    ori a3,zero,3616
    ori t3,zero,0x0780
    mtc2 t3,$v20.e0
    ori t3,zero,1
    mtc2 t3,$v20.e1
    ori t3,zero,65535
    mtc2 t3,$v20.e2
    ori t3,zero,4096
    mtc2 t3,$v20.e3
    ori t3,zero,1024
    mtc2 t3,$v20.e4
    vxor $v29,$v29,$v29
    ctc2 zero,COP2_CTRL_VCO
    move k0,zero
    addiu k1,s6,-2
    nop
    nop
    vor $v28,$v29,$v20.e1
    vor $v30,$v29,$v20.e2
    drain
    bnez k1,Stripe
    nop
    dma a1,s3,191,$2
    drain
.globl Stripe
Stripe:
move s7,gp
    ori s0,zero,2080
    beqz k1,Tile
    move t2,a1
.Lzero:
    sqv $v29,0,0,t2
    sqv $v29,0,16,t2
    sqv $v29,0,32,t2
    sqv $v29,0,48,t2
    sqv $v29,0,64,t2
    sqv $v29,0,80,t2
    sqv $v29,0,96,t2
    sqv $v29,0,112,t2
    sqv $v29,0,128,t2
    sqv $v29,0,144,t2
    sqv $v29,0,160,t2
    sqv $v29,0,176,t2
.globl Tile
Tile:
drain
    move t4,s5
    xori s5,s5,1040
    addiu s7,s7,-1
    addiu t3,s4,-1
    or t2,t3,s7
    beqz t2,.Laux
    nop
    beqz s6,.LnextA
    nop
    beqz s7,.LnextA
    nop
    dma s5,s2,1031,$2
    b .Laux
    addiu s2,s2,1032
.LnextA:
    dma s5,s1,1031,$2
    addiu s1,s1,1032
.Laux:
    bne s7,zero,.Lmaybeout
    nop
    bnez k1,.Lmaybeout
    nop
    beqz t3,.Lready
    addiu t2,s3,192
    dma a3,t2,191,$2
    b .Lready
    nop
.Lmaybeout:
    beqz k0,.Lready
    addiu t2,s3,-192
    dma a2,t2,191,$3
    move k0,zero
.Lready:
    addiu t5,t4,1024
    ldv $v21,0,0,t5
    move t6,a1
    ori t7,zero,2
.globl Bias
Bias:
    lqv $v00,0,0,s0
    lqv $v01,0,16,s0
    lqv $v02,0,32,s0
    lqv $v03,0,48,s0
    lqv $v04,0,64,s0
    vmudm $v31,$v00,$v20.e4
    lqv $v05,0,80,s0
    vmadm $v31,$v01,$v20.e4
    lqv $v06,0,96,s0
    vmadm $v31,$v02,$v20.e4
    lqv $v07,0,112,s0
    vmadm $v31,$v03,$v20.e4
    vmadm $v31,$v04,$v20.e4
    vmadm $v31,$v05,$v20.e4
    vmadm $v31,$v06,$v20.e4
    vmadm $v31,$v07,$v20.e4
    vsar $v26,COP2_ACC_LO
    vsar $v27,COP2_ACC_MD
    nop
    nop
    nop
    nop
    nop
    vmudn $v31,$v26,$v20.e1
    vmadh $v31,$v27,$v20.e1
    vmadm $v31,$v28,$v26.q1
    vmadh $v31,$v28,$v27.q1
    vsar $v26,COP2_ACC_LO
    vsar $v27,COP2_ACC_MD
    nop
    nop
    nop
    nop
    nop
    vmudn $v31,$v26,$v20.e1
    vmadh $v31,$v27,$v20.e1
    vmadm $v31,$v28,$v26.h2
    vmadh $v31,$v28,$v27.h2
    vsar $v26,COP2_ACC_LO
    vsar $v27,COP2_ACC_MD
    nop
    nop
    nop
    nop
    nop
    vmudn $v31,$v26,$v20.e1
    vmadh $v31,$v27,$v20.e1
    vmadm $v31,$v28,$v26.e4
    vmadh $v31,$v28,$v27.e4
    vsar $v26,COP2_ACC_LO
    vsar $v27,COP2_ACC_MD
.globl Half
Half:
.globl LowLoop
LowLoop:
    vmudh $v31,$v29,$v29
    move t1,t4
.Llo:
    luv $v08,0,0,t1
    luv $v09,0,8,t1
    luv $v10,0,16,t1
    luv $v11,0,24,t1
    luv $v12,0,32,t1
    vand $v16,$v08,$v20.e0
    luv $v13,0,40,t1
    vand $v17,$v09,$v20.e0
    luv $v14,0,48,t1
    vand $v18,$v10,$v20.e0
    luv $v15,0,56,t1
    vand $v19,$v11,$v20.e0
    luv $v08,0,64,t1
    vmadh $v31,$v16,$v00.e0
    vand $v16,$v12,$v20.e0
    luv $v09,0,72,t1
    vmadh $v31,$v17,$v00.e1
    vand $v17,$v13,$v20.e0
    luv $v10,0,80,t1
    vmadh $v31,$v18,$v00.e2
    vand $v18,$v14,$v20.e0
    luv $v11,0,88,t1
    vmadh $v31,$v19,$v00.e3
    vand $v19,$v15,$v20.e0
    luv $v12,0,96,t1
    vmadh $v31,$v16,$v00.e4
    vand $v16,$v08,$v20.e0
    luv $v13,0,104,t1
    vmadh $v31,$v17,$v00.e5
    vand $v17,$v09,$v20.e0
    luv $v14,0,112,t1
    vmadh $v31,$v18,$v00.e6
    vand $v18,$v10,$v20.e0
    luv $v15,0,120,t1
    vmadh $v31,$v19,$v00.e7
    vand $v19,$v11,$v20.e0
    luv $v08,0,128,t1
    vmadh $v31,$v16,$v01.e0
    vand $v16,$v12,$v20.e0
    luv $v09,0,136,t1
    vmadh $v31,$v17,$v01.e1
    vand $v17,$v13,$v20.e0
    luv $v10,0,144,t1
    vmadh $v31,$v18,$v01.e2
    vand $v18,$v14,$v20.e0
    luv $v11,0,152,t1
    vmadh $v31,$v19,$v01.e3
    vand $v19,$v15,$v20.e0
    luv $v12,0,160,t1
    vmadh $v31,$v16,$v01.e4
    vand $v16,$v08,$v20.e0
    luv $v13,0,168,t1
    vmadh $v31,$v17,$v01.e5
    vand $v17,$v09,$v20.e0
    luv $v14,0,176,t1
    vmadh $v31,$v18,$v01.e6
    vand $v18,$v10,$v20.e0
    luv $v15,0,184,t1
    vmadh $v31,$v19,$v01.e7
    vand $v19,$v11,$v20.e0
    luv $v08,0,192,t1
    vmadh $v31,$v16,$v02.e0
    vand $v16,$v12,$v20.e0
    luv $v09,0,200,t1
    vmadh $v31,$v17,$v02.e1
    vand $v17,$v13,$v20.e0
    luv $v10,0,208,t1
    vmadh $v31,$v18,$v02.e2
    vand $v18,$v14,$v20.e0
    luv $v11,0,216,t1
    vmadh $v31,$v19,$v02.e3
    vand $v19,$v15,$v20.e0
    luv $v12,0,224,t1
    vmadh $v31,$v16,$v02.e4
    vand $v16,$v08,$v20.e0
    luv $v13,0,232,t1
    vmadh $v31,$v17,$v02.e5
    vand $v17,$v09,$v20.e0
    luv $v14,0,240,t1
    vmadh $v31,$v18,$v02.e6
    vand $v18,$v10,$v20.e0
    luv $v15,0,248,t1
    vmadh $v31,$v19,$v02.e7
    vand $v19,$v11,$v20.e0
    luv $v08,0,256,t1
    vmadh $v31,$v16,$v03.e0
    vand $v16,$v12,$v20.e0
    luv $v09,0,264,t1
    vmadh $v31,$v17,$v03.e1
    vand $v17,$v13,$v20.e0
    luv $v10,0,272,t1
    vmadh $v31,$v18,$v03.e2
    vand $v18,$v14,$v20.e0
    luv $v11,0,280,t1
    vmadh $v31,$v19,$v03.e3
    vand $v19,$v15,$v20.e0
    luv $v12,0,288,t1
    vmadh $v31,$v16,$v03.e4
    vand $v16,$v08,$v20.e0
    luv $v13,0,296,t1
    vmadh $v31,$v17,$v03.e5
    vand $v17,$v09,$v20.e0
    luv $v14,0,304,t1
    vmadh $v31,$v18,$v03.e6
    vand $v18,$v10,$v20.e0
    luv $v15,0,312,t1
    vmadh $v31,$v19,$v03.e7
    vand $v19,$v11,$v20.e0
    luv $v08,0,320,t1
    vmadh $v31,$v16,$v04.e0
    vand $v16,$v12,$v20.e0
    luv $v09,0,328,t1
    vmadh $v31,$v17,$v04.e1
    vand $v17,$v13,$v20.e0
    luv $v10,0,336,t1
    vmadh $v31,$v18,$v04.e2
    vand $v18,$v14,$v20.e0
    luv $v11,0,344,t1
    vmadh $v31,$v19,$v04.e3
    vand $v19,$v15,$v20.e0
    luv $v12,0,352,t1
    vmadh $v31,$v16,$v04.e4
    vand $v16,$v08,$v20.e0
    luv $v13,0,360,t1
    vmadh $v31,$v17,$v04.e5
    vand $v17,$v09,$v20.e0
    luv $v14,0,368,t1
    vmadh $v31,$v18,$v04.e6
    vand $v18,$v10,$v20.e0
    luv $v15,0,376,t1
    vmadh $v31,$v19,$v04.e7
    vand $v19,$v11,$v20.e0
    luv $v08,0,384,t1
    vmadh $v31,$v16,$v05.e0
    vand $v16,$v12,$v20.e0
    luv $v09,0,392,t1
    vmadh $v31,$v17,$v05.e1
    vand $v17,$v13,$v20.e0
    luv $v10,0,400,t1
    vmadh $v31,$v18,$v05.e2
    vand $v18,$v14,$v20.e0
    luv $v11,0,408,t1
    vmadh $v31,$v19,$v05.e3
    vand $v19,$v15,$v20.e0
    luv $v12,0,416,t1
    vmadh $v31,$v16,$v05.e4
    vand $v16,$v08,$v20.e0
    luv $v13,0,424,t1
    vmadh $v31,$v17,$v05.e5
    vand $v17,$v09,$v20.e0
    luv $v14,0,432,t1
    vmadh $v31,$v18,$v05.e6
    vand $v18,$v10,$v20.e0
    luv $v15,0,440,t1
    vmadh $v31,$v19,$v05.e7
    vand $v19,$v11,$v20.e0
    luv $v08,0,448,t1
    vmadh $v31,$v16,$v06.e0
    vand $v16,$v12,$v20.e0
    luv $v09,0,456,t1
    vmadh $v31,$v17,$v06.e1
    vand $v17,$v13,$v20.e0
    luv $v10,0,464,t1
    vmadh $v31,$v18,$v06.e2
    vand $v18,$v14,$v20.e0
    luv $v11,0,472,t1
    vmadh $v31,$v19,$v06.e3
    vand $v19,$v15,$v20.e0
    luv $v12,0,480,t1
    vmadh $v31,$v16,$v06.e4
    vand $v16,$v08,$v20.e0
    luv $v13,0,488,t1
    vmadh $v31,$v17,$v06.e5
    vand $v17,$v09,$v20.e0
    luv $v14,0,496,t1
    vmadh $v31,$v18,$v06.e6
    vand $v18,$v10,$v20.e0
    luv $v15,0,504,t1
    vmadh $v31,$v19,$v06.e7
    vand $v19,$v11,$v20.e0
    vmadh $v31,$v16,$v07.e0
    vand $v16,$v12,$v20.e0
    vmadh $v31,$v17,$v07.e1
    vand $v17,$v13,$v20.e0
    vmadh $v31,$v18,$v07.e2
    vand $v18,$v14,$v20.e0
    vmadh $v31,$v19,$v07.e3
    vand $v19,$v15,$v20.e0
    vmadh $v31,$v16,$v07.e4
    vmadh $v31,$v17,$v07.e5
    vmadh $v31,$v18,$v07.e6
    vmadh $v31,$v19,$v07.e7
.globl CombinedLoop
CombinedLoop:
    vsar $v22,COP2_ACC_MD
    nop
    vsar $v23,COP2_ACC_HI
    nop
    move t1,t4
    nop
    nop
    vmudn $v31,$v22,$v20.e2
    vmadh $v31,$v23,$v20.e2
.Lhi:
    luv $v08,0,0,t1
    luv $v09,0,8,t1
    luv $v10,0,16,t1
    luv $v11,0,24,t1
    luv $v12,0,32,t1
    vmadn $v31,$v08,$v00.e0
    luv $v13,0,40,t1
    vmadn $v31,$v09,$v00.e1
    luv $v14,0,48,t1
    vmadn $v31,$v10,$v00.e2
    luv $v15,0,56,t1
    vmadn $v31,$v11,$v00.e3
    luv $v08,0,64,t1
    vmadn $v31,$v12,$v00.e4
    luv $v09,0,72,t1
    vmadn $v31,$v13,$v00.e5
    luv $v10,0,80,t1
    vmadn $v31,$v14,$v00.e6
    luv $v11,0,88,t1
    vmadn $v31,$v15,$v00.e7
    luv $v12,0,96,t1
    vmadn $v31,$v08,$v01.e0
    luv $v13,0,104,t1
    vmadn $v31,$v09,$v01.e1
    luv $v14,0,112,t1
    vmadn $v31,$v10,$v01.e2
    luv $v15,0,120,t1
    vmadn $v31,$v11,$v01.e3
    luv $v08,0,128,t1
    vmadn $v31,$v12,$v01.e4
    luv $v09,0,136,t1
    vmadn $v31,$v13,$v01.e5
    luv $v10,0,144,t1
    vmadn $v31,$v14,$v01.e6
    luv $v11,0,152,t1
    vmadn $v31,$v15,$v01.e7
    luv $v12,0,160,t1
    vmadn $v31,$v08,$v02.e0
    luv $v13,0,168,t1
    vmadn $v31,$v09,$v02.e1
    luv $v14,0,176,t1
    vmadn $v31,$v10,$v02.e2
    luv $v15,0,184,t1
    vmadn $v31,$v11,$v02.e3
    luv $v08,0,192,t1
    vmadn $v31,$v12,$v02.e4
    luv $v09,0,200,t1
    vmadn $v31,$v13,$v02.e5
    luv $v10,0,208,t1
    vmadn $v31,$v14,$v02.e6
    luv $v11,0,216,t1
    vmadn $v31,$v15,$v02.e7
    luv $v12,0,224,t1
    vmadn $v31,$v08,$v03.e0
    luv $v13,0,232,t1
    vmadn $v31,$v09,$v03.e1
    luv $v14,0,240,t1
    vmadn $v31,$v10,$v03.e2
    luv $v15,0,248,t1
    vmadn $v31,$v11,$v03.e3
    luv $v08,0,256,t1
    vmadn $v31,$v12,$v03.e4
    luv $v09,0,264,t1
    vmadn $v31,$v13,$v03.e5
    luv $v10,0,272,t1
    vmadn $v31,$v14,$v03.e6
    luv $v11,0,280,t1
    vmadn $v31,$v15,$v03.e7
    luv $v12,0,288,t1
    vmadn $v31,$v08,$v04.e0
    luv $v13,0,296,t1
    vmadn $v31,$v09,$v04.e1
    luv $v14,0,304,t1
    vmadn $v31,$v10,$v04.e2
    luv $v15,0,312,t1
    vmadn $v31,$v11,$v04.e3
    luv $v08,0,320,t1
    vmadn $v31,$v12,$v04.e4
    luv $v09,0,328,t1
    vmadn $v31,$v13,$v04.e5
    luv $v10,0,336,t1
    vmadn $v31,$v14,$v04.e6
    luv $v11,0,344,t1
    vmadn $v31,$v15,$v04.e7
    luv $v12,0,352,t1
    vmadn $v31,$v08,$v05.e0
    luv $v13,0,360,t1
    vmadn $v31,$v09,$v05.e1
    luv $v14,0,368,t1
    vmadn $v31,$v10,$v05.e2
    luv $v15,0,376,t1
    vmadn $v31,$v11,$v05.e3
    luv $v08,0,384,t1
    vmadn $v31,$v12,$v05.e4
    luv $v09,0,392,t1
    vmadn $v31,$v13,$v05.e5
    luv $v10,0,400,t1
    vmadn $v31,$v14,$v05.e6
    luv $v11,0,408,t1
    vmadn $v31,$v15,$v05.e7
    luv $v12,0,416,t1
    vmadn $v31,$v08,$v06.e0
    luv $v13,0,424,t1
    vmadn $v31,$v09,$v06.e1
    luv $v14,0,432,t1
    vmadn $v31,$v10,$v06.e2
    luv $v15,0,440,t1
    vmadn $v31,$v11,$v06.e3
    luv $v08,0,448,t1
    vmadn $v31,$v12,$v06.e4
    luv $v09,0,456,t1
    vmadn $v31,$v13,$v06.e5
    luv $v10,0,464,t1
    vmadn $v31,$v14,$v06.e6
    luv $v11,0,472,t1
    vmadn $v31,$v15,$v06.e7
    luv $v12,0,480,t1
    vmadn $v31,$v08,$v07.e0
    luv $v13,0,488,t1
    vmadn $v31,$v09,$v07.e1
    luv $v14,0,496,t1
    vmadn $v31,$v10,$v07.e2
    luv $v15,0,504,t1
    vmadn $v31,$v11,$v07.e3
    vmadn $v31,$v12,$v07.e4
    vmadn $v31,$v13,$v07.e5
    vmadn $v31,$v14,$v07.e6
    vmadn $v31,$v15,$v07.e7
.globl Scale
Scale:
vsar $v12,COP2_ACC_LO
    lqv $v09,0,16,t6
    vsar $v13,COP2_ACC_MD
    lqv $v10,0,80,t6
    vsar $v14,COP2_ACC_HI
    nop
    nop
    nop
    vmudl $v31,$v12,$v20.e3
    vmadn $v31,$v13,$v20.e3
    vmadh $v31,$v14,$v20.e3
    vmadm $v31,$v30,$v26.e0
    vmadh $v31,$v30,$v27.e0
    vsar $v24,COP2_ACC_LO
    lqv $v11,0,144,t6
    vsar $v25,COP2_ACC_MD
    lqv $v08,0,0,t6
    nop
    nop
    nop
    vmudl $v31,$v24,$v21.e1
    vmadm $v31,$v25,$v21.e1
    vmadn $v31,$v09,$v20.e1
    vsar $v12,COP2_ACC_LO
    vsar $v13,COP2_ACC_MD
    vmudn $v31,$v10,$v20.e1
    vmadh $v31,$v11,$v20.e1
    nop
    nop
    nop
    vmadn $v31,$v28,$v13
    vsar $v14,COP2_ACC_LO
    vsar $v15,COP2_ACC_MD
    sqv $v12,0,16,t6
    nop
    nop
    nop
    sqv $v14,0,80,t6
    sqv $v15,0,144,t6
    vmudn $v31,$v22,$v20.e1
    vmadh $v31,$v23,$v20.e1
    vmadm $v31,$v30,$v26.e0
    vmadh $v31,$v30,$v27.e0
    vsar $v24,COP2_ACC_LO
    lqv $v10,0,64,t6
    vsar $v25,COP2_ACC_MD
    lqv $v11,0,128,t6
    nop
    nop
    nop
    vmudl $v31,$v24,$v21.e0
    vmadm $v31,$v25,$v21.e0
    vmadn $v31,$v08,$v20.e1
    vsar $v12,COP2_ACC_LO
    vsar $v13,COP2_ACC_MD
    vmudn $v31,$v10,$v20.e1
    vmadh $v31,$v11,$v20.e1
    addiu t7,t7,-1
    nop
    nop
    vmadn $v31,$v28,$v13
    vsar $v14,COP2_ACC_LO
    vsar $v15,COP2_ACC_MD
    sqv $v12,0,0,t6
    addiu t4,t4,512
    nop
    nop
    nop
    sqv $v14,0,64,t6
    sqv $v15,0,128,t6
addiu t5,t5,4
    lsv $v21,0,0,t5
    addiu t0,t5,2
    lsv $v21,2,0,t0
    bnez t7,Half
    addiu t6,t6,32
    bnez s7,Tile
    addiu s0,s0,128
.globl Retire
Retire:
addiu s4,s4,-1
    move t1,a2
    move a2,a1
    move a1,a3
    move a3,t1
    addiu s3,s3,192
    bnez s4,Stripe
    ori k0,zero,1
    drain
    addiu t2,s3,-192
    dma a2,t2,191,$3
    drain
    jr ra
    nop
.data
.balign 8
.word 0,0
