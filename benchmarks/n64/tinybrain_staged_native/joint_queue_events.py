"""First warm rolling groups with suffix posts attributed before gate consumption."""
from resident_frequency_build import edit
import joint_events


def apply(unit, source):
    if unit.name == "packed_kernels.c":
        return source  # This profile observes the CPU edges only.
    s = joint_events.apply(unit, source)
    if unit.name != "native.c":
        return s
    anchor = "unsigned je_live,je_job;"
    s = edit(s, anchor, anchor + """
static unsigned je_suffix,je_first,je_wanted,je_in_ready;""")
    # Reserve the suffix jobs before the retained gate can allocate its own
    # range. The SD descriptor can retire during that intervening gate group.
    anchor = "    jg_init(&suffix.cursor,"
    s = edit(s, anchor, """    if (je_live) {
        je_suffix=je_max+1;
        je_max+=MRD_DOWN_PACKETS;
        je_emit(je_suffix,23,1,je_now(),mr_wave.layer<<24 | expert<<16 | MRD_GATE_PACKETS);
    }
""" + anchor)
    anchor = "    v8c_cont_submit(&controller,suffix.first+a->request,a->cart);"
    s = edit(s, anchor, """    unsigned saved_job=je_job;
    if (je_live) je_job=je_suffix+a->request;
""" + anchor + """
    if (je_live) {
        unsigned index=(unsigned)(a-suffix_rows[suffix.layer]);
        je_record(14,a->opcode,je_now(),index<<16 | (unsigned)a->cart<<8 | a->ram);
        je_job=saved_job;
    }""")
    anchor = "    jv_begin(JV_RING,mx_bypass_roll[layer].rows,"
    s = edit(s, anchor, """    if (je_live) je_emit(je_max+1,23,0,je_now(),layer<<24 | batch->expert<<16);
""" + anchor)
    s = edit(s, """        je_group=je_max+1;
        je_max+=requests;""", """        je_first=(kind==JV_RING && requests==12) ? 16u : 0u;
        if (je_first && je_suffix) {
            je_group=je_suffix;
            je_suffix=0;
        } else {
            je_group=je_max+1;
            je_max+=requests;
        }""")
    s = edit(s, "layer<<24 | detail<<16 | request);",
                "layer<<24 | detail<<16 | (je_first+request));")
    s = edit(s, "    je_job=je_group+a->request;",
                "    je_job=je_group+a->request;\n    je_wanted=je_first+jv.wanted;")
    # Suppress non-READY polls (e.g. PI join and full drain). Use the same
    # Count bracket as v8c_roll.wait so the two sums reconcile exactly.
    s = edit(s, "if (need) je_emit(je_sd", "if (je_in_ready && need) je_emit(je_sd")
    anchor = "    if (p->ready) v8c_retain(c,254);"
    s = edit(s, anchor, anchor + "\n    if (je_live) je_in_ready=1;")
    anchor = "    v8c_roll.wait+=cost;"
    return edit(s, anchor, anchor + """
    if (je_live) {
        je_in_ready=0;
        je_record(24,je_wanted,t,cost);
    }""")


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
