"""Stream the accepted rank guest with the depth comparison's geometry."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = "benchmarks/n64/q8_sd_rank/"

def blob(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"d0484e574:{BASE}{name}"], cwd=HERE, text=True
    )

source, main = blob("stream.py").split('if __name__ == "__main__":', 1)
rank = {"__name__": "accepted_rank", "__file__": __file__}
exec(compile(source, BASE + "stream.py", "exec"), rank)
edit = rank["edit"]
rank["ARMS"] = [
    "d22_0", "d32_1", "d42_2", "d43_3", "d33_4", "d23_5",
    "d23_6", "d33_7", "d43_8", "d42_9", "d32_10", "d22_11",
]
rank["MASKS"] = [23, 31, 95, 127, 63, 55, 55, 63, 127, 95, 31, 23]
prefix = rank["prefix"]
parent_overlay = prefix["overlay"]
parent_host = rank["host"]

def host(text):
    text = parent_host(text)
    text = edit(text, """        {8,18,28,38,48}, {8,16,26,36,46}, {8,17,26,36,46}, {8,18,26,36,46}, {8,16,24,34,44},""",
                """        {8,16,24,34,44}, {8,15,23,33,43}, {8,14,22,32,42},
        {8,14,21,31,41}, {8,15,22,32,42}, {8,16,23,33,43},""")
    text = edit(text, "arm < 5 ? arm : 9 - arm", "arm < 6 ? arm : 11 - arm")
    text = edit(text, "            assert(pi_source(e, 0) == CART_SCRATCH);",
                """            for (unsigned page = 0; page < 4; ++page)
                assert(pi_source(e, page * PI_PAGE) == CART_SCRATCH + page * PI_PAGE);""")
    text = edit(text, """                    assert(cart == (routed ? EARLY_CART + (2 * (off / PI_PAGE) + e) * PI_PAGE + off % PI_PAGE
                                           : CART_SCRATCH + off));""",
                """                    if (routed) {
                        const unsigned slot = (cart - EARLY_CART) / PI_PAGE;
                        assert(slot < 7 && (rank_mask & (1u << slot)));
                        assert(early_offsets[slot] == early_offsets[e] + (off / PI_PAGE) * EARLY_SECTORS);
                        assert(early_page[slot] == off / PI_PAGE);
                        assert(cart % PI_PAGE == off % PI_PAGE);
                    } else {
                        assert(cart == CART_SCRATCH + off);
                    }""")
    text = edit(text, "head = job_base(e) + 8;",
                "head = jobs < 8 ? next : job_base(e) + 8;")
    text = edit(text, "{0, 5, 3, 10, 15}", "{23, 31, 95, 127, 63, 55}")
    text = edit(text, "    assert(early_offsets[0] == 4896 && early_offsets[3] == 7600 && early_offsets[7] + EARLY_SECTORS == EARLY_LAST);",
                """    static const unsigned expected_offsets[] = {4896,7344,5152,5408,7600,7856,5664,10048};
    for (unsigned slot = 0; slot < EARLY_JOBS; ++slot)
        assert(early_offsets[slot] == expected_offsets[slot]);
    assert(early_offsets[7] + EARLY_SECTORS == EARLY_LAST);""")
    return edit(text, "arms=10,terminals=48/46/46/46/44/44/46/46/46/48",
                "arms=12,terminals=44/43/42/41/42/43/43/42/41/42/43/44")

def handoff(text):
    text = edit(text, "EARLY_LAST = 17136 + EARLY_SECTORS", "EARLY_LAST = 10048 + EARLY_SECTORS")
    text = edit(text, "{4896,7344,5152,7600,10048,12240,12496,17136};",
                """{4896,7344,5152,5408,7600,7856,5664,10048};
static const unsigned hot_slot[2][4] = {{0,2,3,6}, {1,4,5,7}};
static const unsigned early_page[EARLY_JOBS] = {0,0,1,2,1,2,3,1};""")
    text = edit(text, "    return ((rank_mask >> ordinal) & 1u) + ((rank_mask >> (ordinal + 2)) & 1u);",
                """    unsigned pages = 0;
    while (pages < (ordinal == 0 ? 4u : 3u) &&
           (rank_mask & (1u << hot_slot[ordinal][pages])))
        ++pages;
    return pages;""")
    text = edit(text, "unsigned slot = 2 * (offset / PI_PAGE) + ordinal;",
                "unsigned slot = hot_slot[ordinal][offset / PI_PAGE];")
    return edit(text, "    if (!posted && next == expert + 1 && observed >= job_base(expert) + 8 && ack >= 1424)",
                """    const unsigned base = job_base(expert);
    const unsigned jobs = job_base(expert + 1) - base;
    if (!posted && next == expert + 1 && observed >= base + (jobs < 8 ? jobs : 8) && ack >= 1424)""")

class Input(rank["Input"]):
    def read_text(self):
        text = super().read_text()
        if self.name == "handoff.h":
            return handoff(text)
        if self.name == "early.inc":
            return edit(text, "slot / 2 * PI_PAGE", "early_page[slot] * PI_PAGE")
        return text

def overlay(name, text):
    text = parent_overlay(name, text)
    if name == "q8_sd_overlap.c":
        text = edit(text, "code=8,mask=15,early_jobs=8/8/8/8/8/8/8/8/8/8,",
                    "code=19,mask=127,early_jobs=8/8/8/8/8/8/8/8/8/8/8/8,")
        return edit(text, '"q8_sd_rank"', '"q8_sd_depth"')
    return text

rank.update(Input=Input, host=host)
prefix["overlay"] = overlay

if __name__ == "__main__":
    main = main.replace("q8_sd_rank", "q8_sd_depth").replace("T64 Q8 SD Rank", "T64 Q8 SD Depth")
    main = main.replace("sdrank27", "sddepth27").replace('"rank", *sys.argv', '"depth", *sys.argv')
    exec(compile("if True:" + main, BASE + "stream.py", "exec"), rank)
