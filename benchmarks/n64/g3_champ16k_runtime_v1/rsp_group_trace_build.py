"""Prototype opt-in RSP group trace overlay transformation.

The trace is not wired into the sustained ROM builder: a caller must configure
command 3, provide a bounded coherent RDRAM buffer, drain it, and verify the
trace. The transform is kept separate so the default overlay is unchanged.
"""


def instrument(asm):
    if 'sw zero, 40(t0)' in asm:
        raise ValueError('group counter and trace exceed RSP instruction memory')
    def replace(old, new):
        nonlocal asm
        if asm.count(old) != 1:
            raise ValueError('paired overlay anchor drift: ' + old[:50])
        asm = asm.replace(old, new, 1)

    replace(' RSPQ_DefineCommand ScaledGemv_FenceInit, 4\n',
            ' RSPQ_DefineCommand ScaledGemv_FenceInit, 4\n'
            ' RSPQ_DefineCommand ScaledGemv_TraceInit, 12\n')
    # Eleven pairs, trace pointers, then one sampled prefetch and group count.
    # D256/D512 source uses a conditional saved-state size. Trace consumes the
    # final 112 DMEM bytes and cannot coexist with D640's full-sized state.
    # Keep the existing D256/D512 trace image unchanged, fail closed for D640.
    replace('#include <rsp_queue.inc>',
            '#include <rsp_queue.inc>\n#if E_D_CFG == 640\n#error "D640 RSP trace exceeds DMEM"\n#endif')
    replace('#define GV_STATE_BYTES 0xD10', '#define GV_STATE_BYTES 0xD80')
    replace('#define GV_PARAM (%lo(GV_STATE)+0xCE0)',
            '#define GV_PARAM (%lo(GV_STATE)+0xCE0)\n'
            '#define GV_GROUP_TRACE (%lo(GV_STATE)+0xD10)\n'
            '#define GV_TRACE_NEXT (%lo(GV_STATE)+0xD68)\n'
            '#define GV_TRACE_END (%lo(GV_STATE)+0xD6C)\n'
            '#define GV_TRACE_ISSUE (%lo(GV_STATE)+0xD70)\n'
            '#define GV_TRACE_GROUPS (%lo(GV_STATE)+0xD74)')

    # Share the sample code to recover IMEM for the DMA stamp.  Calls add a
    # branch and return at each edge, and hence perturb measured intervals.
    replace('.Lbatch_group_loop:\n', '.Lbatch_group_loop:\n jal .Ltrace_sample\n li t3, 0\n')
    replace('\n move t0, s3\n move s3, k0\n',
            '\n jal .Ltrace_sample\n li t3, 4\n move t0, s3\n move s3, k0\n')
    # This particular transfer is 1024 contiguous bytes, after a full-idle
    # wait, and its DMEM address is not used after issue. Inline the SDK's
    # register writes so the clock read is immediately before the issue.
    # Only instrument the shared D256/D512 prefetch; D640 has a second DMA sequence
    # of this shape but intentionally fails closed for trace mode.
    prefix = '#if E_D_CFG == 512 || E_D_CFG == 256\n beqz t0, .Lbatch_no_prefetch\n move s4, k0\n'
    replace(prefix + ' li t0, 1023\n move t1, zero\n jal DMAInAsync\n nop\n li t4, GV_PARAM',
            prefix + ' li t0, 1023\n mtc0 s0, COP0_DMA_RAMADDR\n mtc0 s4, COP0_DMA_SPADDR\n'
            ' mfc0 t2, COP0_DP_CLOCK\n mtc0 t0, COP0_DMA_READ\n'
            ' sw t2, GV_TRACE_ISSUE(zero)\n li t4, GV_PARAM')
    # Output DMA is already queued. Add a second DMA; the next chunk waits
    # for DMA idle before overwriting this staging area. If bounds or shape
    # are invalid, disable further trace output rather than writing out of bounds.
    old = ' jal DMAOutAsync\n nop\n\n addiu s2, 1\n lw t0, 28(t4)'
    new = ''' jal DMAOutAsync
 nop
 li t4, GV_PARAM
 lw t0, 24(t4)
 sltiu t2, t0, 12
 beqz t2, .Ltrace_disable
 sw t0, GV_TRACE_GROUPS(zero)
 beqz t0, .Ltrace_disable
 nop
 li t0, 104
 li t4, GV_TRACE_NEXT
 lw s0, 0(t4)
 beqz s0, .Ltrace_flushed
 addu t3, s0, t0
 lw t2, 4(t4)
 sltu t2, t2, t3
 bnez t2, .Ltrace_disable
 nop
 sw t3, 0(t4)
 addiu t0, t0, -1
 li s4, GV_GROUP_TRACE
 move t1, zero
 jal DMAOutAsync
 nop
 b .Ltrace_flushed
 nop
.Ltrace_disable:
 li t4, GV_TRACE_NEXT
 sw zero, 0(t4)
.Ltrace_flushed:
 li t4, GV_PARAM
 addiu s2, 1
 lw t0, 28(t4)'''
    replace(old, new)
    asm += '''
.Ltrace_sample:
 li t0, GV_PARAM
 lw t1, 24(t0)
 subu t1, t1, s6
 sltiu t2, t1, 11
 beqz t2, .Ltrace_sample_return
 sll t1, t1, 3
 addiu t1, t1, GV_GROUP_TRACE
 addu t1, t1, t3
 mfc0 t0, COP0_DP_CLOCK
 mfc0 t2, COP0_SP_STATUS
 sll t0, t0, 8
 srl t0, t0, 8
 andi t2, t2, (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)
 sll t2, t2, 22
 or t0, t0, t2
 sw t0, 0(t1)
.Ltrace_sample_return:
 jr ra
 nop

# a0 is the command word (id in the top byte), not an argument.
# a1/a2: 8-byte-aligned physical start/end, or a1=0 to disable.
ScaledGemv_TraceInit:
 li t0, GV_TRACE_NEXT
 sw a1, 0(t0)
 sw a2, 4(t0)
 jr ra
 nop
'''
    return asm
