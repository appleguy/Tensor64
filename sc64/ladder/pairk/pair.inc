.globl Pair
Pair:
    /* When 4032=0 run the single descriptor, otherwise full pair. */
    lw t1,4032(zero)
    nop
    bnez t1,.Lpair
    nop
    jal Matrix
    nop
    break
    nop
.Lpair:
    sw zero,4088(zero)
.Lexpert:
    lw t0,4088(zero)
    lw t2,4036(zero)
    lw t1,4044(t0)
    lw t3,4052(zero)
    sw t2,4000(zero)
    sw t1,4004(zero)
    sw t3,4012(zero)
    ori t5,zero,2
    ori t6,zero,8
    sw t5,4016(zero)
    sw t6,4020(zero)
    sw zero,4024(zero)
    jal Matrix
    nop
    lw t1,4004(zero)
    lw t2,4040(zero)
    lw t3,4052(zero)
    addiu t1,t1,16512
    sw t2,4000(zero)
    addiu t3,t3,384
    sw t1,4004(zero)
    sw t3,4012(zero)
    ori t5,zero,1
    sw t5,4016(zero)
    jal Matrix
    nop
    jal Activate
    nop
    lw t0,4088(zero)
    ori t1,zero,4
    beqz t0,.Lexpert
    sw t1,4088(zero)
    lw t0,4052(zero)
    lw t1,4044(zero)
    lw t2,4048(zero)
    lw t3,4064(zero)
    lw t4,4068(zero)
    addiu t0,t0,576
    addiu t1,t1,24768
    addiu t2,t2,24768
    sw t0,4000(zero)
    sw t1,4004(zero)
    sw t2,4008(zero)
    sw t3,4012(zero)
    ori t5,zero,16
    ori t6,zero,2
    sw t5,4016(zero)
    sw t6,4020(zero)
    sw t4,4024(zero)
    jal Matrix
    nop
    break
    nop
.globl Activate
Activate:
    /* Between matvec calls the weights and vectors are dead. Stage:
       G 0:384 U 384:576 Us 576:768 LUT 768:1280,
       lookup and up temporaries at 1280,1408; H at 1536. */
    lw t1,4052(zero)
    lw t2,4056(zero)
    dma zero,t1,575,$2
    ori t3,zero,576
    dma t3,t2,191,$2
    lw s0,4072(zero)
    lw s1,4076(zero)
    lw s2,4088(zero)
    lw t4,4060(zero)
    lw s3,4080(s2)
    ori t3,zero,768
    mtc2 s3,$v25.e0
    drain
    dma t3,t4,511,$2
    move t1,zero
    move t2,zero
    ori t3,zero,2
    drain
.Lactstripe:
    ori t4,zero,32
.Lact:
    /* Reconstruct signed i32, required range for G and U. */
    lhu t5,0(t1)
    lh t6,64(t1)
    lhu t7,384(t1)
    lh t8,448(t1)
    sll t6,t6,16
    or t6,t6,t5
    sll t8,t8,16
    or t8,t8,t7
    srav t6,t6,s0
    srav t8,t8,s1
    slti t9,t6,128
    bnez t9,.Lgl
    slti t9,t6,-128
    ori t6,zero,127
.Lgl:
    beqz t9,.Lgu
    slti t9,t8,8192
    addiu t6,zero,-128
.Lgu:
    bnez t9,.Lul
    slti t9,t8,-8191
    ori t8,zero,8191
.Lul:
    beqz t9,.Luu
    sll t6,t6,1
    addiu t8,zero,-8191
.Luu:
    lh t5,1024(t6)
    sh t8,1408(t2)
    sh t5,1280(t2)
    addiu t2,t2,2
    addiu t4,t4,-1
    bnez t4,.Lact
    addiu t1,t1,2
    addiu t3,t3,-1
    bnez t3,.Lactstripe
    addiu t1,t1,128
    ori t1,zero,1280
    ori t2,zero,8
.Lmultiply:
    lqv $v00,0,0,t1
    lqv $v01,0,128,t1
    addiu t2,t2,-1
    nop
    nop
    nop
    nop
    vmulf $v02,$v00,$v01
    nop
    nop
    nop
    nop
    nop
    nop
    vmulf $v03,$v02,$v25.e0
    nop
    nop
    nop
    nop
    sqv $v03,0,256,t1
    bnez t2,.Lmultiply
    addiu t1,t1,16
    lw t2,4052(zero)
    sll t4,s2,5
    addiu t2,t2,576
    addu t2,t2,t4
    ori t3,zero,1536
    dma t3,t2,127,$3
    drain
    jr ra
    nop
