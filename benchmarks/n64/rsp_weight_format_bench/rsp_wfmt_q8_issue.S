#include <rsp.inc>

.set noreorder
.text
.globl _start

/* Each octet enters with its activation and v0..v3 loaded. */
.macro first_four act, woff, first
    lpv $v04, 0, (\woff + 32), t1
    \first $v30, $v00, \act\().e0
    lpv $v05, 0, (\woff + 40), t1
    vmadh $v30, $v01, \act\().e1
    lpv $v06, 0, (\woff + 48), t1
    vmadh $v30, $v02, \act\().e2
    lpv $v07, 0, (\woff + 56), t1
    vmadh $v30, $v03, \act\().e3
.endm

/* The remaining multiplies read v4..v7 and the old activation. */
.macro next_octet act, next, xoff, woff
    lqv \next, 0, \xoff, t0
    vmadh $v30, $v04, \act\().e4
    lpv $v00, 0, (\woff + 0), t1
    vmadh $v30, $v05, \act\().e5
    lpv $v01, 0, (\woff + 8), t1
    vmadh $v30, $v06, \act\().e6
    lpv $v02, 0, (\woff + 16), t1
    vmadh $v30, $v07, \act\().e7
    lpv $v03, 0, (\woff + 24), t1
.endm

_start:
#ifdef Q8_ISSUE_RESIDENT
    b .Lsetup
    addiu t0, zero, 0
    b .Lsetup
    addiu t0, zero, 512
    b .Lsetup
    addiu t0, zero, 1024
.Lsetup:
    addiu t1, zero, 1536
    addiu t2, zero, 3584
#else
    addiu t0, zero, 0
    addiu t1, zero, 512
    addiu t2, zero, 2560
#endif
#if defined(Q8_ISSUE_RESIDENT) && !defined(Q8_BIASED_PACKET)
    /* Match the packet dot loop PC while skipping its constant setup. */
    b .Lblock
    addiu t3, zero, 8
    .org 0x50
#else
    addiu t3, zero, 8
#endif
#ifdef Q8_BIASED_PACKET
    addiu t4, zero, 256
    mtc2 t4, $v26, 0
    addiu t4, zero, 1
    mtc2 t4, $v27, 0
    addiu t4, zero, 0x4b40
    mtc2 t4, $v28, 0
    vxor $v23, $v23, $v23
    /* Wait for v23 before broadcasting 1 from v27. */
    nop
    nop
    nop
    vor $v27, $v23, $v27.e0
    .balign 8
#endif
.Lblock:
    lqv $v24, 0, 0, t0
    lpv $v00, 0, 0, t1
    lpv $v01, 0, 8, t1
    lpv $v02, 0, 16, t1
    lpv $v03, 0, 24, t1
    first_four $v24,   0, vmudh
    next_octet $v24, $v25, 16,  64
    first_four $v25,  64, vmadh
    next_octet $v25, $v24, 32, 128
    first_four $v24, 128, vmadh
    next_octet $v24, $v25, 48, 192
    first_four $v25, 192, vmadh
    vmadh $v30, $v04, $v25.e4
    addiu t0, t0, 64
    vmadh $v30, $v05, $v25.e5
    addiu t1, t1, 256
    vmadh $v30, $v06, $v25.e6
    addiu t3, t3, -1
    vmadh $v30, $v07, $v25.e7
    vsar $v31, COP2_ACC_HI
    vsar $v30, COP2_ACC_MD
#ifdef Q8_BIASED_PACKET
    /* M is unsigned and only its high byte contributes. H is signed. */
    nop
    nop
    nop
    vmudl $v29, $v30, $v26.e0
    vmadm $v29, $v31, $v26.e0
    vmadh $v29, $v27, $v28.e0
    vsar $v31, COP2_ACC_MD
    vsar $v30, COP2_ACC_LO
    nop
    nop
    nop
    .irp lane,0,1,2,3,4,5,6,7
        ssv $v31, (2 * \lane), (4 * \lane), t2
        ssv $v30, (2 * \lane), (4 * \lane + 2), t2
    .endr
#else
    sqv $v31, 0, 0, t2
    sqv $v30, 0, 16, t2
#endif
    bgtz t3, .Lblock
    addiu t2, t2, 32
    mtc0 zero, COP0_SEMAPHORE
    break
    nop

.data
.align 3
.word 0, 0
