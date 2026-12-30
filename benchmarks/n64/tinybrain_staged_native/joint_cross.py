"""Bind a first-down sidecar to the exact split, preserving both KEEP fences."""
from pathlib import Path
import json

from resident_frequency_build import edit


def bind(args, cfg):
    import whole_cross_chunk
    expected = whole_cross_chunk.from_bound(
        args.split_schedule, args.cold_schedule, args.placement,
        description=cfg["description"], grant_path=args.placement_grant)
    edges = expected["edges"]
    if (json.loads(args.cross_chunk.read_text()) != expected or
            [e["layer"] for e in edges] != list(range(12)) or
            any((e["left"], e["right"]) != (15, 16) for e in edges)):
        raise ValueError("cross-chunk offer differs from bound b18 cuts")
    tables = ",".join("{%d,%d}" % (e["sectors"],e["guard_bytes"]) for e in edges)
    code = edit(Path(__file__).with_suffix(".inc").read_text(), "CROSS_EDGES", tables)

    def apply(unit, data):
        if unit.name != "native.c":
            return data
        # Keep read-only head actions beyond the fixed V table in this expanded link.
        data = edit(data, " jg_head_two[]", ' jg_head_two[] __attribute__((section(".data.cross_head")))')
        anchor = "static int js_step("
        data = edit(data, anchor, code+"\n"+anchor)
        guard = "        if (js.kind==4) mr_guard(c,js.slot,true);"
        data = edit(data, guard, "        if (cross_adopt(c,&t)) break;\n" + guard)
        data = edit(data, "        v8c_roll_split_ready(c,&t);", "        cross_ready(c,&t);")
        data = edit(data, "rc!=JG_DONE || v8c_roll_split_owned()", "rc!=JG_DONE || cross_owned(&controller)")
        data = edit(data, "i!=chunk->first || v8c_roll_split_owned()", "i!=chunk->first || cross_owned(c)")
        anchor = "    if (js.chunk && (hit || js.kind!=(unsigned)kind || !js.consumed))"
        data = edit(data, anchor, """    if (cross.ticket.key && (kind!=4 || hit || js.chunk ||
        mr_wave.next%MR_BANDS!=16 || cross_owned(c))) v8c_retain(c,276);
""" + anchor)
        anchor = "        chunk->actions[js.cursor.next].request!=js.wanted)\n        v8c_retain(c,276);"
        data = edit(data, anchor, anchor+"\n    cross_post(c);")
        end = "r->page,r->slot,r->wait,r->admit);\n        }"
        return edit(data, end, end+r"""
        for (unsigned i=1;i<end;i++) {
            const struct cross_count *b=cross_counts+i;
            debugf(TAG ",CROSS,i=%u,post=%u,claim=%u,sectors=%u,issue=%u,wait=%u,span=%u\n",
                   i,b->post,b->claim,b->sectors,b->issue,b->wait,b->span);
        }""")
    return apply
