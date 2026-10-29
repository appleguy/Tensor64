#include <rsp_queue.inc>
.set noreorder
.set at

#define MP_ACT      (%lo(MP_STATE)+0x000)
#define MP_WEIGHT   (%lo(MP_STATE)+0x400)
#define MP_META     (%lo(MP_STATE)+0x800)
#define MP_DOT      (%lo(MP_STATE)+0x940)
#define MP_OUT_LO   (%lo(MP_STATE)+0x960)
#define MP_OUT_HI   (%lo(MP_STATE)+0xB60)
#define MP_CONSTS   (%lo(MP_STATE)+0xDA0)
#define MP_TRACE_PTR (%lo(MP_STATE)+0xD80)

.data
RSPQ_BeginOverlayHeader
#ifdef T64MP_Q6_TRACE
 #define MP_CMD_SIZE 32
 RSPQ_DefineCommand Multipos_Group_Trace, MP_CMD_SIZE
#else
 #define MP_CMD_SIZE 28
 RSPQ_DefineCommand Multipos_Group, MP_CMD_SIZE
#endif
RSPQ_EndOverlayHeader
RSPQ_BeginSavedState
 .align 4
MP_STATE: .ds.b 0xDA0
RSPQ_EndSavedState
.align 4
MP_CONST_DATA:
 .half 15,15,15,15,15,15,15,15
 .half 4096,4096,4096,4096,4096,4096,4096,4096
 .half 256,256,256,256,256,256,256,256
 .half 16,16,16,16,16,16,16,16

.text
.macro unpack_preloaded
    vand  $v00, $v03, $v24
    vand  $v04, $v07, $v24
    vand  $v08, $v11, $v24
    vand  $v12, $v15, $v24
    vmudl $v01, $v03, $v25
    vmudl $v05, $v07, $v25
    vmudl $v09, $v11, $v25
    vmudl $v13, $v15, $v25
    vand  $v01, $v01, $v24
    vand  $v05, $v05, $v24
    vand  $v09, $v09, $v24
    vand  $v13, $v13, $v24
    vmudl $v02, $v03, $v26
    vmudl $v06, $v07, $v26
    vmudl $v10, $v11, $v26
    vmudl $v14, $v15, $v26
    vand  $v02, $v02, $v24
    vand  $v06, $v06, $v24
    vand  $v10, $v10, $v24
    vand  $v14, $v14, $v24
    vmudl $v03, $v03, $v27
    vmudl $v07, $v07, $v27
    vmudl $v11, $v11, $v27
    vmudl $v15, $v15, $v27
.endm

.macro load_unpack
    lqv $v03, 0, 0x00, t8
    lqv $v07, 0, 0x10, t8
    lqv $v11, 0, 0x20, t8
    lqv $v15, 0, 0x30, t8
    unpack_preloaded
.endm

.macro dot_and_accumulate
    sll t0, s5, 7
    sll t1, s4, 5
    addu t9, t0, t1
    /* RSPQ places MP_STATE after its own DMEM header/buffers, not at zero. */
    addiu t9, t9, MP_ACT
    lqv $v16, 0, 0x00, t9
    lqv $v17, 0, 0x10, t9
    li t6, MP_DOT
    lqv $v18, 0, 0x00, t6
    lqv $v19, 0, 0x10, t6
    vmudh $v28, $v00, $v16.e0
    vmadh $v28, $v01, $v16.e1
    vmadh $v28, $v02, $v16.e2
    vmadh $v28, $v03, $v16.e3
    vmadh $v28, $v04, $v16.e4
    vmadh $v28, $v05, $v16.e5
    vmadh $v28, $v06, $v16.e6
    vmadh $v28, $v07, $v16.e7
    vmadh $v28, $v08, $v17.e0
    vmadh $v28, $v09, $v17.e1
    vmadh $v28, $v10, $v17.e2
    vmadh $v28, $v11, $v17.e3
    vmadh $v28, $v12, $v17.e4
    vmadh $v28, $v13, $v17.e5
    vmadh $v28, $v14, $v17.e6
    vmadh $v28, $v15, $v17.e7
    vsar $v29, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    nop
    nop
    vaddc $v29, $v29, $v18
    vadd  $v30, $v30, $v19
    /* The VU result is not readable by SQV until four issue slots later. */
    nop
    nop
    sqv $v29, 0, 0x00, t6
    sqv $v30, 0, 0x10, t6
.endm

.macro reused_dot_address
    beqz s5, .Ldot_primary_\@
    nop
    addiu t0, s5, -1
    sll t0, t0, 5
    sll t1, s1, 7
    addu t6, t0, t1
    addiu t6, MP_ACT
    b .Ldot_address_done_\@
    nop
.Ldot_primary_\@:
    li t6, MP_DOT
.Ldot_address_done_\@:
.endm

.macro dot_decoded_for_position
    /* Preserve v00-v15 until all M positions consume this decoded slice. */
    sll t0, s5, 7
    sll t1, s4, 5
    addu t9, t0, t1
    addiu t9, MP_ACT
    lqv $v16, 0, 0x00, t9
    lqv $v17, 0, 0x10, t9
    reused_dot_address
    lqv $v18, 0, 0x00, t6
    lqv $v19, 0, 0x10, t6
    vmudh $v28, $v00, $v16.e0
    vmadh $v28, $v01, $v16.e1
    vmadh $v28, $v02, $v16.e2
    vmadh $v28, $v03, $v16.e3
    vmadh $v28, $v04, $v16.e4
    vmadh $v28, $v05, $v16.e5
    vmadh $v28, $v06, $v16.e6
    vmadh $v28, $v07, $v16.e7
    vmadh $v28, $v08, $v17.e0
    vmadh $v28, $v09, $v17.e1
    vmadh $v28, $v10, $v17.e2
    vmadh $v28, $v11, $v17.e3
    vmadh $v28, $v12, $v17.e4
    vmadh $v28, $v13, $v17.e5
    vmadh $v28, $v14, $v17.e6
    vmadh $v28, $v15, $v17.e7
    vsar $v29, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    nop
    nop
    vaddc $v29, $v29, $v18
    vadd  $v30, $v30, $v19
    nop
    nop
    sqv $v29, 0, 0x00, t6
    sqv $v30, 0, 0x10, t6
.endm

.macro correct_reused_position
    /* Same deferred correction as A, after the decoded vector is dead. */
    sll t0, s2, 3
    sll t1, s3, 1
    addu t0, t0, t1
    addiu t0, MP_META
    lhu t7, 0(t0)
    sllv t0, s2, s6
    addu t0, t0, s5
    sll t0, t0, 2
    li t1, MP_META
    addiu t1, 64
    addu t0, t0, t1
    lw t2, 0(t0)
    sll t2, t2, 3
    sra t3, t2, 16

    reused_dot_address
    lqv $v29, 0, 0x00, t6
    lqv $v30, 0, 0x10, t6
    mtc2 t2, $v08.e0
    mtc2 t3, $v09.e0
    nop
    nop
    nop
    vsubc $v29, $v29, $v08.e0
    vsub  $v30, $v30, $v09.e0
    andi t0, t7, 511
    sll t0, t0, 7
    mtc2 t0, $v01.e0
    srl t7, t7, 9
    mtc2 t7, $v02.e0
    nop
    nop
    nop
    vmudl $v28, $v29, $v01.e0
    vmadm $v28, $v30, $v01.e0
    vmadn $v28, $v29, $v02.e0
    vmadh $v28, $v30, $v02.e0
    vsar $v12, COP2_ACC_LO
    vsar $v14, COP2_ACC_MD

    sll t0, s5, 6
    sll t1, s3, 4
    addu t0, t0, t1
    addiu t5, t0, MP_OUT_LO
    addiu t6, t0, MP_OUT_HI
    lqv $v04, 0, 0x00, t5
    lqv $v05, 0, 0x00, t6
    nop
    nop
    vaddc $v12, $v12, $v04
    vadd  $v14, $v14, $v05
    nop
    nop
    sqv $v12, 0, 0x00, t5
    sqv $v14, 0, 0x00, t6
.endm

.macro compute_decoded_reuse
    li t0, MP_CONSTS
    lqv $v24, 0, 0x00, t0
    lqv $v25, 0, 0x10, t0
    lqv $v26, 0, 0x20, t0
    lqv $v27, 0, 0x30, t0
    ctc2 zero, COP2_CTRL_VCO
    li s3, 0
.Lreuse_rows_\@:
    vxor $v31, $v31, $v31
    move s5, zero
.Lreuse_clear_\@:
    reused_dot_address
    sqv $v31, 0, 0x00, t6
    sqv $v31, 0, 0x10, t6
    addiu s5, 1
    bne s5, s1, .Lreuse_clear_\@
    nop

    li s4, 0
.Lreuse_slices_\@:
    sll t0, s3, 8
    sll t1, s4, 6
    addu t8, t0, t1
    addiu t8, MP_WEIGHT
    load_unpack
    move s5, zero
.Lreuse_positions_\@:
    dot_decoded_for_position
    addiu s5, 1
    bne s5, s1, .Lreuse_positions_\@
    nop
    addiu s4, 1
    slti t0, s4, 4
    bnez t0, .Lreuse_slices_\@
    nop

    move s5, zero
.Lreuse_corrections_\@:
    correct_reused_position
    addiu s5, 1
    bne s5, s1, .Lreuse_corrections_\@
    nop
    addiu s3, 1
    slti t0, s3, 4
    bnez t0, .Lreuse_rows_\@
    nop
.endm

/* One position's 32x64 Q6 contribution. The current W group is retained in
 * MP_WEIGHT while A advances p; S deliberately reloads that group per p. */
.macro compute_position
    li t0, MP_CONSTS
    lqv $v24, 0, 0x00, t0
    lqv $v25, 0, 0x10, t0
    lqv $v26, 0, 0x20, t0
    lqv $v27, 0, 0x30, t0
    ctc2 zero, COP2_CTRL_VCO

    li s3, 0
.Lrow_group_\@:
    vxor $v31, $v31, $v31
    li t0, MP_DOT
    sqv $v31, 0, 0x00, t0
    sqv $v31, 0, 0x10, t0
    li s4, 0
.Lcolumn_slice_\@:
    sll t0, s3, 8
    sll t1, s4, 6
    addu t8, t0, t1
    addiu t8, MP_WEIGHT
    load_unpack
    dot_and_accumulate
    addiu s4, 1
    slti t0, s4, 4
    bnez t0, .Lcolumn_slice_\@
    nop

    /* D -= 8*sum(X), then exact floor(D*S/512), matching command 1. */
    sll t0, s2, 3
    sll t1, s3, 1
    addu t0, t0, t1
    addiu t0, MP_META
    lhu t7, 0(t0)
    sllv t0, s2, s6
    addu t0, t0, s5
    sll t0, t0, 2
    li t1, MP_META
    addiu t1, 64
    addu t0, t0, t1
    lw t2, 0(t0)
    sll t2, t2, 3
    sra t3, t2, 16

    li t6, MP_DOT
    lqv $v29, 0, 0x00, t6
    lqv $v30, 0, 0x10, t6
    mtc2 t2, $v08.e0
    mtc2 t3, $v09.e0
    /* Preserve the four-issue-slot scalar-to-VU transfer latency. */
    nop
    nop
    nop
    vsubc $v29, $v29, $v08.e0
    vsub  $v30, $v30, $v09.e0
    andi t0, t7, 511
    sll t0, t0, 7
    mtc2 t0, $v01.e0
    srl t7, t7, 9
    mtc2 t7, $v02.e0
    /* MTC2 values must retire before the multiply reads them. */
    nop
    nop
    nop
    vmudl $v28, $v29, $v01.e0
    vmadm $v28, $v30, $v01.e0
    vmadn $v28, $v29, $v02.e0
    vmadh $v28, $v30, $v02.e0
    vsar $v12, COP2_ACC_LO
    vsar $v14, COP2_ACC_MD

    sll t0, s5, 6
    sll t1, s3, 4
    addu t0, t0, t1
    addiu t5, t0, MP_OUT_LO
    addiu t6, t0, MP_OUT_HI
    lqv $v04, 0, 0x00, t5
    lqv $v05, 0, 0x00, t6
    nop
    nop
    vaddc $v12, $v12, $v04
    vadd  $v14, $v14, $v05
    /* Keep the four-cycle VU writeback gap before the DMEM stores. */
    nop
    nop
    sqv $v12, 0, 0x00, t5
    sqv $v14, 0, 0x00, t6

    addiu s3, 1
    slti t0, s3, 4
    bnez t0, .Lrow_group_\@
    nop
.endm

.text
#ifdef T64MP_Q6_TRACE
Multipos_Group_Trace:
    li t0, MP_TRACE_PTR
    lw t1, CMD_ADDR(28,MP_CMD_SIZE) # DMEM snapshot destination
    sw t1, 0(t0)
#else
Multipos_Group:
#endif
    move s7, ra
    lw t0, CMD_ADDR(16,MP_CMD_SIZE) # M
    move s1, t0
    lw t0, CMD_ADDR(20,MP_CMD_SIZE) # schedule: 0=A, 1=S, 2=N
    move k0, t0
    lw t0, CMD_ADDR(24,MP_CMD_SIZE) # K group index
    move s2, t0
    sll t0, s1, 6                # high plane immediately follows low plane
    addu k1, a3, t0

    /* Compact sum metadata uses M entries per K group. */
    li s6, 0
    li t0, 1
.Lposition_stride:
    beq t0, s1, .Lposition_stride_ready
    nop
    sll t0, t0, 1
    addiu s6, 1
    b .Lposition_stride
    nop
.Lposition_stride_ready:

    bnez s2, .Lgroup_initialized
    nop
    vxor $v31, $v31, $v31
    li t0, MP_OUT_LO
    li t1, MP_OUT_HI
    sll t2, s1, 2                # 16-byte vectors per plane
.Lzero_output:
    sqv $v31, 0, 0x00, t0
    sqv $v31, 0, 0x00, t1
    addiu t0, 16
    addiu t1, 16
    addiu t2, -1
    bnez t2, .Lzero_output
    nop
    li t0, 2
    beq k0, t0, .Lgroup_initialized
    nop
    move s0, a2
    li s4, MP_META
    sll t0, s1, 5
    addiu t0, 63                # 64 scale bytes + 32*M sum bytes - 1
    move t1, zero
    jal DMAIn
    nop

.Lgroup_initialized:
    li t0, 2
    beq k0, t0, .Lgroup_done
    nop
    li t0, 3
    beq k0, t0, .Ldecoded_reuse_dispatch
    nop
    li t0, 1
    beq k0, t0, .Lserial_schedule
    nop

.Lschedule_a:
    /* A: one W DMA and one contiguous M-activation DMA for this K group. */
    move s0, a0
    li s4, MP_WEIGHT
    li t0, 1023
    move t1, zero
    jal DMAIn
    nop
    move s0, a1
    li s4, MP_ACT
    sll t0, s1, 7
    addiu t0, -1
    move t1, zero
    jal DMAIn
    nop
    move s5, zero
.Lreuse_position:
    compute_position
    addiu s5, 1
    bne s5, s1, .Lreuse_position
    nop
    b .Lgroup_done
    nop

.Ldecoded_reuse_dispatch:
    /* MP_DOT holds position zero; the remaining 32*(M-1) B fit in ACT at
     * M=2/4. M=8 needs 224 B with only 64 B left in the full layout; M=1
     * is the baseline case. Those sizes therefore use schedule A here. */
    li t0, 2
    beq s1, t0, .Ldecoded_reuse_run
    nop
    li t0, 4
    beq s1, t0, .Ldecoded_reuse_run
    nop
    b .Lschedule_a
    nop
.Ldecoded_reuse_run:
    move s0, a0
    li s4, MP_WEIGHT
    li t0, 1023
    move t1, zero
    jal DMAIn
    nop
    move s0, a1
    li s4, MP_ACT
    sll t0, s1, 7
    addiu t0, -1
    move t1, zero
    jal DMAIn
    nop
    compute_decoded_reuse
    b .Lgroup_done
    nop

.Lserial_schedule:
    /* S: transfer the same W group again for each serial activation. */
    move s5, zero
.Lserial_position:
    move s0, a0
    li s4, MP_WEIGHT
    li t0, 1023
    move t1, zero
    jal DMAIn
    nop
    sll t0, s5, 7
    addu s0, a1, t0
    addu s4, t0, zero
    addiu s4, MP_ACT
    li t0, 127
    move t1, zero
    jal DMAIn
    nop
    compute_position
    addiu s5, 1
    bne s5, s1, .Lserial_position
    nop

.Lgroup_done:
    addiu t0, s2, -7
    bnez t0, .Lcommand_return
    nop
    /* The same terminal path drains two contiguous output planes for A/S/N. */
    move s0, a3
    li s4, MP_OUT_LO
    sll t0, s1, 6
    addiu t0, -1
    move t1, zero
    jal DMAOut
    nop
    move s0, k1
    li s4, MP_OUT_HI
    sll t0, s1, 6
    addiu t0, -1
    move t1, zero
    jal DMAOut
    nop
    jal DMAWaitIdle
    nop

.Lcommand_return:
#ifdef T64MP_Q6_TRACE
    /* Trace-only command snapshots inputs, metadata, accumulators, and output
     * DMEM after this group. The normal 28-byte command remains unchanged. */
    li t0, MP_TRACE_PTR
    lw s0, 0(t0)
    beqz s0, .Ltrace_return
    nop
    li s4, MP_STATE
    li t0, 0xDA0-1
    move t1, zero
    jal DMAOut
    nop
.Ltrace_return:
#endif
    jr s7
    nop
