"""Opt-in router command after first_cpu.inline_router."""
from pathlib import Path
from mixed_direct_build import edit

def assemble(remote, folder, sdk):
    from joint_imem_v8 import assemble_payload
    assemble_payload(remote, folder, sdk, "router", Path(__file__).with_suffix(".S").read_text(),
                     "086c2d0817f16651e2397c1859ec7162451654564cdda17cd7a63b1a7ac118b5")

def apply(unit, data):
    from first_cpu import inline_router
    data = inline_router(unit, data)
    if unit.name != "packed_kernels.c":
        return data
    data = edit(data, """    if (!transfer(0, rt_act, sizeof rt_acts[0], false) ||
        (!reuse_steps && !transfer(0xe00, matrix->step, sizeof matrix->step, false)))
        goto fault;
""", """    if (!wait_sp(DMA_MASK | SP_STATUS_HALTED, SP_STATUS_HALTED))
        goto fault;
    SP_DMEM[CONFIG/4 + 2] = PhysicalAddr(rt_act);
    SP_DMEM[CONFIG/4 + 3] = PhysicalAddr(rt_out);
    SP_DMEM[CONFIG/4 + 4] = reuse_steps;
""")
    return edit(data, """    /* Already joined: the mailbox at e30 can be returned directly. */
    *SP_DMA_SPADDR = 0xe30;
    *SP_DMA_RAMADDR = PhysicalAddr(rt_out);
    *SP_DMA_WRLEN = sizeof rt_out - 1u;
    if (!wait_sp(DMA_MASK, 0))
        goto fault;
""", "")

# Author — Codex GPT-6 · rsp-moves · 01a2cd09-4ef9-7771-b952-2640331c5670
