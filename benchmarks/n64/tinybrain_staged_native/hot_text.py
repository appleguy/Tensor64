"""Less work and fewer instruction-cache misses for each band.

joint_wave_build.py --lean applies this last. The queue already checks where a band lands and the
timeline comes from the emulator or an event build, so the reader's clocks and its second landing
check go. The functions that run for every band are linked next to each other: the VR4300's
instruction cache is direct mapped and holds 16 KB, and they were spread over 340 KB.
"""
import os
import re
import shlex

from mixed_direct_build import edit

# In link order. The first 16 KB cannot evict each other. libdragon's interrupt entry is one unit.
HOT = """vq_quick vq_quick_after inthandler.o __MI_handler vq_irq vq_start vq_step disable_interrupts enable_interrupts get_ticks
data_cache_hit_invalidate data_cache_hit_writeback data_cache_hit_writeback_invalidate dma_read_raw_async
packet_ready tbmt_read_begin tbmt_read_end mrd_lookup v8c_peek vs_read vs_pi v8x_execute __wrap_v8x_execute.part.0 mr_join
aa_read aa_release vs_take vq_wait tb_pk_q4f_done tb_pk_q4f_join jip_project __wrap_tb_pk_project tb_pk_q4o_start
tb_pk_q4f_convert vs_give_now transfer exec_project jc_release
tb_pk_project_q6_down q6d_fold vs_skip vs_fill project_matrix jva_read jva_release vs_fill_dense""".split()


def native(data):
    data, n = re.subn(r"(static void packet_ready\(void \*ctx,void \*dst,size_t n\)\n\{\n)    if \((.*)\) wrong_landing=true;\n"
                      r"    \+\+ready_count;\n    \(void\)get_ticks\(\);\n",
                      r"\1    if (false && (\2)) wrong_landing=true;\n    ++ready_count;\n", data)
    if n != 1:
        raise ValueError("packet_ready moved")
    data = edit(data, "void tbmt_read_begin(void)\n{\n", "void tbmt_read_begin(void)\n{\n    if (true) return;\n")
    return edit(data, "    w->reads++;\n    w->chunks+=", "    w->reads++;\n    if (true) return;\n    w->chunks+=")


def kernels(data):
    data = edit(data, "        jip_event(id,0,0);\n", "")
    data = edit(data, "        jip_event(CODE_Q4S,0,0);\n", "")
    return edit(data, "static void q6d_fold(", "static __attribute__((noinline)) void q6d_fold(")


def apply(unit, data):
    part = {"native.c": native, "packed_kernels.c": kernels}.get(unit.name)
    return part(data) if part else data


def link(args, sdk, *, base=None, step_gap=0, tail=False):
    """Put HOT first in .text, in whatever linker script the build already uses."""
    from bank_link import redirect
    cmd = list(base(args, sdk) if base else args)
    if "/n64.ld" not in cmd[cmd.index("staged") - 1]:
        cmd = redirect(cmd, sdk, [], before_ctors=True)
    rows = ". = ALIGN(32); " + " ".join(
        f"*{n}(.text)" if n.endswith(".o") else f"*(.text.{n}) *(.text.{n}.*)" for n in HOT) + " . = ALIGN(16);"
    # Preserve the ax-link1184 symbol addresses with the smaller Q4 exponent consumer.
    if os.environ.get("T64_Q4_EXP") == "1" and os.environ.get("T64_Q4_EXP_PAD") == "1":
        after = "*(.text.tb_pk_q4f_convert.*)"
        rows = edit(rows, after, after + " . += 128;")
    if step_gap:
        # Change the cache indices of the code following the queue interrupt.
        # Reduce --shift-data by the same amount to keep the buffers in place.
        after = "*(.text.vq_step.*)"
        rows = edit(rows, after, after + f" . += {step_gap};")
    at, script = cmd.index("staged") - 1, shlex.quote(sdk + "/mips64-elf/lib/n64.ld")
    if cmd[at].count(script) != 1:
        raise ValueError("unexpected SDK linker stream: " + cmd[at][:600])
    awk = "/^[[:space:]]*[*][(][.]text[)]/{print hot} {print}"
    if tail:
        awk = '/^[[:space:]]*__text_end[[:space:]]*=/{print "*(.groupf.text) . = ALIGN(16);"} ' + awk
    cmd[at] = cmd[at].replace(script, "<(awk -v hot=" + shlex.quote(rows) +
                              " " + shlex.quote(awk) + " " + script + ")")
    return cmd

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
