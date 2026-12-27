"""Stream the accepted depth fixture with matched carry policies."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = "benchmarks/n64/q8_sd_depth/"

source = subprocess.check_output(
    ["git", "cat-file", "blob", f"1df923ae4:{BASE}stream.py"], cwd=HERE, text=True
).rsplit('if __name__ == "__main__":', 1)
depth = {"__name__": "accepted_depth", "__file__": __file__}
exec(compile(source[0], BASE + "stream.py", "exec"), depth)
rank = depth["rank"]
rank["ARMS"] = [
    "c33_0", "l33_1", "c43_2", "l43_3", "c23_4", "l23_5",
    "l23_6", "c23_7", "l43_8", "c43_9", "l33_10", "c33_11",
]
rank["MASKS"] = [63, 63, 127, 127, 55, 55, 55, 55, 127, 127, 63, 63]
prefix = depth["prefix"]
edit = depth["edit"]
parent_overlay = prefix["overlay"]
parent_handoff = depth["handoff"]
parent_host = rank["host"]

def handoff(text):
    return parent_handoff(text) + (HERE / "carry.inc").read_text()

def host(text):
    text = parent_host(text)
    text = edit(text, """        {8,16,24,34,44}, {8,15,23,33,43}, {8,14,22,32,42},
        {8,14,21,31,41}, {8,15,22,32,42}, {8,16,23,33,43},""",
                """        {8,15,22,32,42}, {8,15,22,32,42}, {8,14,21,31,41},
        {8,14,21,31,41}, {8,16,23,33,43}, {8,16,23,33,43},""")
    text = edit(text, "{23, 31, 95, 127, 63, 55}", "{63, 63, 127, 127, 55, 55}")
    text = edit(text, "    unsigned pieces = 0;", "    unsigned pieces = 0, upper_carries = 0;")
    text = edit(text, "                for (unsigned off = start; off < end;) {",
                """                const unsigned low = burst_size(pi_source(e, start), end - start);
                const unsigned upper = end - start - low;
                const unsigned skip = carry_skip(true, low, end - start);
                assert(!carry_skip(false, low, end - start));
                assert(skip == (upper > low ? low : 0));
                if (skip && b) {
                    assert(duo_look_ready(true, b, fence, fence));
                    assert(!duo_look_ready(true, b, fence - 1, fence));
                    assert(burst_size(pi_source(e, start + skip), upper) == upper);
                    assert(joined_prefix(start, end, upper, true, false) == start);
                    assert(joined_prefix(start, end, low, false, true) == end);
                    ++upper_carries;
                }
                assert(!duo_look_ready(true, BANDS, fence, fence));
                for (unsigned off = start; off < end;) {""")
    text = edit(text, "terminals=44/43/42/41/42/43/43/42/41/42/43/44",
                "terminals=42/42/41/41/43/43/43/43/41/41/42/42")
    return edit(text, '    puts("SDOV,HOST_HANDOFF,',
                '    assert(upper_carries);\n    printf("SDOV,HOST_LONG,eligible_upper_geometries=%u\\n", upper_carries);\n'
                '    puts("SDOV,HOST_HANDOFF,')

def overlay(name, text):
    text = parent_overlay(name, text)
    if name == "q8_sd_overlap.c":
        text = edit(text, '"q8_sd_depth"', '"q8_sd_long"')
        text = edit(text, "kind=expert,index=%u,part=0,offset=", "kind=expert,index=%u,part=%u,offset=")
        return edit(text, "name, bg, e->first, e->offset, e->n, lo, hi);\n            debugf(\"SDOV,RSP_LOOK,",
                    "name, bg, e->first, e->part, e->offset, e->n, lo, hi);\n            debugf(\"SDOV,RSP_LOOK,")
    if name == "q8_sd_duo.inc":
        text = edit(text, "unsigned band = 0, part = 0, offset = 0, end = band_size(0);\n#ifdef SDOV_BRIDGE",
                    "unsigned band = 0, part = 0, offset = 0, end = band_size(0);\n"
                    "        bool upper_joined = false;\n#ifdef SDOV_BRIDGE")
        text = edit(text, """                ++d->pi;
                offset += bytes;
                if (observed < sent""", """                ++d->pi;
                offset = joined_prefix(offset, end, bytes, false, upper_joined);
                upper_joined = false;
                if (observed < sent""")
        text = edit(text, """                unsigned cart = pi_source(b, offset);
                look = (event){.kind = PI_LOOKAHEAD, .first = index + 1,
                               .offset = cart, .n = burst_size(cart, end - offset)};""",
                    """                const unsigned low = burst_size(pi_source(b, offset), end - offset);
                const unsigned skip = carry_skip(long_first, low, end - offset);
                const unsigned at = offset + skip;
                const unsigned cart = pi_source(b, at);
                look = (event){.kind = PI_LOOKAHEAD, .first = index + 1, .part = !!skip,
                               .offset = cart, .n = skip ? end - at : low};""")
        text = edit(text, "d->slots ? run[chain_slot(index + 1)].ram : bundle->ram + offset;",
                    "d->slots ? run[chain_slot(index + 1)].ram + skip : bundle->ram + at;")
        text = edit(text, """#else
                offset += look.n;
                ++part;
#endif
            }
            if (!consumed)""", """#else
                upper_joined = look.part != 0;
                offset = joined_prefix(offset, end, look.n, upper_joined, false);
                part = upper_joined ? 0 : 1;
#endif
            }
            if (!consumed)""")
        return text
    if name == "q8_sd_chain.inc":
        return edit(text, "rank_mask = rank_masks[i];",
                    "rank_mask = rank_masks[i];\n        long_first = names[i][0] == 'l';")
    return text

depth["handoff"] = handoff
rank["host"] = host
prefix["overlay"] = overlay

if __name__ == "__main__":
    main = depth["main"].replace("q8_sd_rank", "q8_sd_long").replace("T64 Q8 SD Rank", "T64 Q8 SD Long")
    main = main.replace("sdrank27", "sdlong27").replace('"rank", *sys.argv', '"long", *sys.argv')
    exec(compile("if True:" + main, BASE + "stream.py", "exec"), rank)
