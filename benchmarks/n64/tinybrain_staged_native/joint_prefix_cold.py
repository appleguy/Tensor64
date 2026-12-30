"""Limit the generated cold expert split to each slot's resident prefix."""

from mixed_direct_build import edit


def apply(data):
    """Lower native.c after the checked cold split and slot helpers are emitted."""
    if "#define JS_EXPERT 1\n" not in data:
        raise ValueError("resident expert prefixes require a checked cold expert split")
    binding = "        chunk=js_experts[mr_wave.layer].chunks+js_experts[mr_wave.layer].index[i];"
    return edit(data, binding, binding + """
        /* The generated gate/up and down chunks have separate KEEP fences.
         * A prefix-only slot uses the first fence, then down owns its keyed bypass. */
        _Static_assert(MRD_GATE_PACKETS==16 && MR_BANDS==28,"V6 expert prefix geometry");
        unsigned expert=mr_wave.batch[mr_wave.next/MR_BANDS];
        unsigned id=mr_wave.slot_by_expert[expert];
        if (id>=mr_wave.count) v8c_retain(c,276);
        unsigned resident_packets=mr_prefix_count(mr_wave.slot+id);
        if ((resident_packets!=MRD_GATE_PACKETS && resident_packets!=MR_BANDS) ||
            i>=resident_packets || chunk->first+chunk->count>resident_packets)
            v8c_retain(c,276);""")
