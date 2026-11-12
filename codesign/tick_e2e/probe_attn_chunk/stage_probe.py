"""Default-off G3 attention DP-clock instrumentation. This module is inert unless selected."""

K_MAGIC = 0x5436344B  # T64K
V_MAGIC = 0x54363456  # T64V


def replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"attention probe anchor drift ({text.count(before)}): {before[:85]!r}")
    return text.replace(before, after, 1)


def _sample_begin(kind: str, iterations: int, stub: bool = False) -> str:
    label = f".L{kind}_probe_start_skip"
    return (
        " srl k1,a3,24\n addiu k1,k1,-1\n"
        f" li t7,{iterations}\n subu t7,t7,s6\n"
        f" bne k1,t7,{label}\n nop\n" +
        (" move fp,zero\n" if stub else " mfc0 fp,COP0_DP_CLOCK\n") +
        f"{label}:\n"
    )


def _sample_end(kind: str, iterations: int, stub: bool = False) -> str:
    label = f".L{kind}_probe_end_skip"
    return (
        " srl k1,a3,24\n addiu k1,k1,-1\n"
        f" li t7,{iterations}\n subu t7,t7,s6\n"
        f" bne k1,t7,{label}\n nop\n" +
        (" move k0,zero\n" if stub else " mfc0 k0,COP0_DP_CLOCK\n") +
        f"{label}:\n"
    )


def _record(kind: str, magic: int) -> str:
    label = f".L{kind}_probe_record_skip"
    return (
        " srl k1,a3,24\n"
        f" beqz k1,{label}\n nop\n"
        " li t7,KW0\n"
        f" li t6,0x{magic:08x}\n"
        " sw t6,0(t7)\n sw a3,4(t7)\n"
        " li t6,0xffffff\n and fp,fp,t6\n and k0,k0,t6\n"
        " sw fp,8(t7)\n sw k0,12(t7)\n"
        f"{label}:\n"
    )


def _emit(kind: str) -> str:
    label = f".L{kind}_probe_emit_skip"
    return (
        " srl k1,a3,24\n"
        f" beqz k1,{label}\n nop\n"
        " sll s0,a3,8\n srl s0,s0,8\n"
        " li s4,KW0\n li t0,15\n move t1,zero\n"
        " jal DMAOut\n nop\n"
        f"{label}:\n"
    )


def patch_rsp(s: str, stub: bool = False) -> str:
    """Time one selected body within each sampled Key/Value command.

    a3 was an ignored literal 128 in the sustained G3 driver. High byte encodes
    chunk index + 1, low 24 bits the RDRAM mailbox. No extra queue words.
    fp/k0 hold selected start/end across subsequent iterations; the short
    mailbox write only happens after the last bank is consumed and result DMA.
    """
    for cmd, kind, n, start, end, magic in (
        ("KeyDot_Run", "k", 16, ".Lk_no_prefetch:\n", " sqv $v30,0,16,t9\n", K_MAGIC),
        ("ValueDot_Run", "v", 8, ".Lv2_no_prefetch:\n", " move t0,s3\n move s3,s1\n", V_MAGIC),
    ):
        # RSPQ owns gp (the queue pointer); keep command argument in a3.
        anchor = (" move t8,s3\n" if kind == "k" else " li t0,8\n subu t0,t0,s6\n")
        s = replace_once(s, start + anchor, start + _sample_begin(kind, n, stub) + anchor)
        if kind == "k":
            s = replace_once(s, end + " move t0,s3\n",
                             end + _sample_end(kind, n, stub) + " move t0,s3\n")
        tail = " move s0,s2\n li s4,KO\n"
        a, sep, rest = s.partition(f"{cmd}:\n")
        if not sep:
            raise ValueError("command missing " + cmd)
        next_cmd = "ValueDot_Run:\n" if kind == "k" else ""
        if next_cmd:
            body, mark, suffix = rest.partition(next_cmd)
            if not mark:
                raise ValueError("Value command missing")
        else:
            body, mark, suffix = rest, "", ""
            body = replace_once(body, end, _sample_end(kind, n, stub) + end)
        body = replace_once(body, tail, _record(kind, magic) + tail)
        body = replace_once(body, " jal DMAOut\n nop\n move ra,s7\n",
                            " jal DMAOut\n nop\n" + _emit(kind) + " move ra,s7\n")
        s = a + sep + body + mark + suffix
    return s


def patch_attention_pipeline(s: str) -> str:
    # The guarded G3 ROM uses the pipelined attention_core bypass, not rsp_key/rsp_val.
    s = replace_once(s, "w7_phys24(raw+h*E_CTX*2+half*128*2), 128);",
                     "w7_phys24(raw+h*E_CTX*2+half*128*2), g3_ac_arg(0,l,h,half));")
    s = replace_once(s, "w7_phys24((half?g3_val_second:g3_val_first)+h*E_HD*2), 128);",
                     "w7_phys24((half?g3_val_second:g3_val_first)+h*E_HD*2), g3_ac_arg(1,l,h,half));")
    return s


def attn_guest(s: str) -> str:
    anchor = "static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {"
    s = replace_once(s, anchor, '#include "g3_attn_chunk_probe.h"\n' + anchor)
    s = replace_once(s, "w7_phys24(raw+h*E_CTX*2+half*128*2), 128);",
                     "w7_phys24(raw+h*E_CTX*2+half*128*2), g3_ac_arg(0,l,h,half));")
    s = replace_once(s, "w7_phys24((half ? g3_val_second : raw)+h*E_HD*2), 128);",
                     "w7_phys24((half ? g3_val_second : raw)+h*E_HD*2), g3_ac_arg(1,l,h,half));")
    s = replace_once(s, "        uint32_t t0=TICKS_READ();",
                     "        g3_ac_begin(pos);\n        uint32_t t0=TICKS_READ();")
    s = replace_once(s, "        uint32_t elapsed=TICKS_READ()-t0;",
                     "        uint32_t elapsed=TICKS_READ()-t0;\n        g3_ac_end(pos);")
    marker = '    w7_log("T64BENCH,G3_SUSTAINED_DONE,'
    s = replace_once(s, marker, "    g3_ac_dump();\n" + marker)
    return s


def fpga_guest(s: str) -> str:
    anchor = "static void stage_hook(unsigned stage, unsigned begin) {"
    s = replace_once(s, anchor, '#include "g3_fpga_prof_probe.h"\n' + anchor)
    s = replace_once(s, "static void stage_hook(unsigned stage, unsigned begin) {\n",
                     "static void stage_hook(unsigned stage, unsigned begin) {\n"
                     "    g3_fpga_stage(stage,begin);\n")
    s = replace_once(s, "    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init();",
                     "    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init();\n"
                     "    g3_fpga_init();")
    s = replace_once(s, "        uint32_t t0=TICKS_READ();",
                     "        g3_fpga_begin(pos);\n        uint32_t t0=TICKS_READ();")
    s = replace_once(s, "        uint32_t elapsed=TICKS_READ()-t0;",
                     "        uint32_t elapsed=TICKS_READ()-t0;\n        g3_fpga_capture(pos,elapsed);")
    marker = '    w7_log("T64BENCH,G3_SUSTAINED_DONE,'
    s = replace_once(s, marker, "    g3_fpga_dump();\n" + marker)
    return s
