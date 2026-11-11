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
            ' RSPQ_DefineCommand ScaledGemv_TraceInit, 8\n')
    # 88-byte staging area for eleven pairs, then two saved pointer words.
    replace('GV_STATE: .ds.b 0xD10', 'GV_STATE: .ds.b 0xD70')
    replace('#define GV_PARAM (%lo(GV_STATE)+0xCE0)',
            '#define GV_PARAM (%lo(GV_STATE)+0xCE0)\n'
            '#define GV_GROUP_TRACE (%lo(GV_STATE)+0xD10)\n'
            '#define GV_TRACE_NEXT (%lo(GV_STATE)+0xD68)\n'
            '#define GV_TRACE_END (%lo(GV_STATE)+0xD6C)')

    def sample(offset, label):
        # Group index = command K groups minus remaining groups. Skip indexes
        # outside the fixed staging area; the flush also rejects K > 11.
        return (f' li t0, GV_PARAM\n lw t1, 24(t0)\n subu t1, t1, s6\n'
                f' sltiu t2, t1, 11\n beqz t2, {label}\n sll t1, t1, 3\n'
                f' addiu t1, t1, GV_GROUP_TRACE\n mfc0 t0, COP0_DP_CLOCK\n'
                f' mfc0 t2, COP0_SP_STATUS\n sll t0, t0, 8\n srl t0, t0, 8\n'
                f' andi t2, t2, (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)\n'
                f' sll t2, t2, 22\n or t0, t0, t2\n sw t0, {offset}(t1)\n{label}:\n')

    replace('.Lbatch_group_loop:\n', '.Lbatch_group_loop:\n' + sample(0, '.Ltrace_start_skip'))
    replace('\n move t0, s3\n move s3, k0\n',
            '\n' + sample(4, '.Ltrace_end_skip') + ' move t0, s3\n move s3, k0\n')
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
 sll t0, t0, 3
 beqz t0, .Ltrace_disable
 nop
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
# a0/a1: 8-byte-aligned physical start/end, or a0=0 to disable.
ScaledGemv_TraceInit:
 li t0, GV_TRACE_NEXT
 sw a0, 0(t0)
 sw a1, 4(t0)
 jr ra
 nop
'''
    return asm
