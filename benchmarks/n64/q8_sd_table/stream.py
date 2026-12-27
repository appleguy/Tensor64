#!/usr/bin/env python3
"""Derive the matched table comparison from the accepted expanded range guest."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REVISION = "772e6dd73dfc61a8f365ece5ce2c5ed2b6d47681"
BASE = "benchmarks/n64/q8_sd_range/stream.py"
source = subprocess.check_output(
    ["git", "cat-file", "blob", f"{REVISION}:{BASE}"], cwd=HERE, text=True
)
source, entry = source.rsplit('if __name__ == "__main__":', 1)
parent = {"__name__": "accepted_range", "__file__": __file__}
exec(compile(source, BASE, "exec"), parent)
edit = parent["edit"]
depth, rank, prefix = (parent[name] for name in ("depth", "rank", "prefix"))
parent_handoff, parent_host, parent_overlay = (parent[name] for name in ("handoff", "host", "overlay"))

ARMS = ["a3222_0", "b3222_1", "a3320_2", "b3320_3", "a2222_4", "b2222_5",
        "b2222_6", "a2222_7", "b3320_8", "a3320_9", "b3222_10", "a3222_11"]
rank.update(ARMS=ARMS, MASKS=[255] * len(ARMS))
parent["MASKS"] = rank["MASKS"]
TERM = "39/39/40/40/40/40/40/40/40/40/39/39"


def handoff(text):
    text = parent_handoff(text)
    text = edit(text, """static const unsigned early_offsets[EARLY_JOBS] = {4896,7344,5152,5408,7600,7856,5664,10048};
static const unsigned hot_slot[2][4] = {{0,2,3,6}, {1,4,5,7}};
static const unsigned early_page[EARLY_JOBS] = {0,0,1,2,1,2,3,1};""", (HERE / "layout.inc").read_text().rstrip())
    text = edit(text, "static bool range_release;\n", "")
    lo = text.index("static unsigned hot_pages(")
    hi = text.index("static unsigned sd_sector(", lo)
    text = text[:lo] + """static unsigned hot_pages(unsigned ordinal)
{
    return route_depth[ordinal];
}

static unsigned hot_sectors(unsigned ordinal)
{
    return hot_pages(ordinal) * EARLY_SECTORS;
}

static unsigned job_base(unsigned ordinal)
{
    unsigned base = early_jobs();
    for (unsigned rank = 0; rank < ordinal; ++rank)
        base += K144_JOBS - hot_pages(rank);
    return base;
}

""" + text[hi:]
    text = edit(text, """        unsigned slot = hot_slot[ordinal][offset / PI_PAGE];
        return EARLY_CART + slot * PI_PAGE + offset % PI_PAGE;""",
                """        unsigned slot = route_slot[ordinal][offset / PI_PAGE];
        return slot_cart(slot) + offset % PI_PAGE;""")
    text = edit(text, "const unsigned need = range_release ? jobs - 4 : (jobs < 8 ? jobs : 8);",
                "const unsigned need = jobs - 4;")
    marker = "/* Keep one audited implementation and require the target to perform the load. */"
    masks = (HERE / "new_masks.inc").read_text()
    text = edit(text, marker, "static const uint8_t new_masks[625] = {\n" + masks + "};\n\n" + marker)
    return edit(text, """static unsigned selected_ranks(char policy, unsigned code)
{
    if (policy == 'b')
        return 0;
    if (policy == 'r')
        return 8;
    return ((const volatile uint8_t *)choice_masks)[code];
}""", """static unsigned selected_ranks(const uint8_t *table, unsigned code)
{
    return ((const volatile uint8_t *)table)[code];
}""")


def host(text):
    text = parent_host(text)
    lo = text.index("    static const unsigned bases[][5] = {")
    hi = text.index("    unsigned pieces", lo)
    text = text[:lo] + """    static const unsigned bases[][5] = {
        {8,15,23,31,39}, {8,15,22,30,40}, {8,16,24,32,40},
    };
    static const unsigned expected_sectors[][8] = {
        {4896,5152,7600,7344,7600,4896,5152,5408},
        {4896,4896,7344,5152,5408,5152,7600,7856},
        {4896,5152,7344,7600,4896,5152,7344,7600},
    };
    static const unsigned expected_owners[][8] = {
        {A0,A1,B1,D0,D1,C0,C1,A2}, {A0,C0,B0,A1,A2,C1,B1,B2}, {A0,A1,B0,B1,C0,C1,D0,D1},
    };
""" + text[hi:]
    text = edit(text, "        range_release = (treatment & 1) != 0;",
                """        const unsigned shape = treatment / 2;
        use_layout(shape);
        for (unsigned slot = 0; slot < EARLY_JOBS; ++slot) {
            unsigned owner = slot_owner(slot);
            assert(owner == expected_owners[shape][slot]);
            assert(owner_sector(owner) == expected_sectors[shape][slot]);
            assert(route_slot[owner / 4][owner % 4] == slot);
            assert(owner_sector(owner) + EARLY_SECTORS <= EARLY_LAST);
        }""")
    lo = text.index("        assert(code == ")
    hi = text.index("        unsigned pi = 0;", lo)
    text = text[:lo] + """        assert(code == layout->code && code == ((const unsigned[]){437,460,312})[shape]);
        assert(selected_ranks(choice_masks, code) == 8);
        assert(selected_ranks(new_masks, code) == 14);
        assert(slot_cart(PERMANENT_SLOT) == 0x02e60000 && slot_owner(PERMANENT_SLOT) == B0);
        if (shape == 0)
            assert(route_slot[1][0] == PERMANENT_SLOT && route_slot[3][0] == 3);
        for (unsigned e = 0; e <= DUO_BUNDLES; ++e)
            assert(job_base(e) == bases[shape][e]);
""" + text[hi:]
    lo = text.index("                    bool routed = ")
    hi = text.index("                    unsigned n = burst_size(", lo)
    text = text[:lo] + """                    const bool temporary = cart >= EARLY_CART && cart < EARLY_END;
                    const bool permanent = cart >= PERMANENT_CART && cart < PERMANENT_CART + PI_PAGE;
                    assert((temporary || permanent) == (off < hot_sectors(e) * SECTOR_BYTES));
                    if (temporary || permanent) {
                        const unsigned slot = permanent ? PERMANENT_SLOT : (cart - EARLY_CART) / PI_PAGE;
                        assert(slot_owner(slot) == 4 * e + off / PI_PAGE);
                        assert(cart % PI_PAGE == off % PI_PAGE);
                        used |= 1u << slot;
                    } else {
                        assert(cart == CART_SCRATCH + off);
                    }
""" + text[hi:]
    text = edit(text, """const unsigned need = base + (range_release ? 6 - hot_pages(e) :
                                              (jobs < 8 ? jobs : 8));""",
                "const unsigned need = base + 6 - hot_pages(e);")
    text = edit(text, """        assert(used == rank_mask);
        assert(used == ((const unsigned[]){127, 127, 31, 31, 63, 63})[treatment]);""",
                "        assert(used == (rank_mask | (layout->permanent ? 1u << PERMANENT_SLOT : 0u)));")
    lo = text.index("    static const unsigned expected_offsets[]")
    hi = text.index("    unsigned checked = 0;", lo)
    text = text[:lo] + text[hi:]
    lo = text.index("                    assert(code == checked ")
    hi = text.index("    assert(upper_carries);", lo)
    text = text[:lo] + """                    assert(code == checked && choice_masks[checked] <= 15 && new_masks[checked] <= 15);
                    assert(selected_ranks(choice_masks, code) == choice_masks[checked]);
                    assert(selected_ranks(new_masks, code) == new_masks[checked++]);
                }
    assert(checked == 625);
    puts("SDOV,HOST_TABLE,entries=625/625,codes=437/460/312,old=8/8/8,new=14/14/14,layouts=3,ok=1");
""" + text[hi:]
    text = edit(text, "thresholds=both", "thresholds=range")
    return edit(text, "terminals=41/41/43/43/42/42/42/42/43/43/41/41", "terminals=" + TERM)


def overlay(name, text):
    text = parent_overlay(name, text)
    if name == "q8_sd_overlap.c":
        text = edit(text, '"q8_sd_range"', '"q8_sd_table"')
        text = edit(text, "fold=4,step=21,token=31920,code=19,mask=127", "layouts=3222/3320/2222,mask=255")
        text = edit(text, "jobs=32/32/32/32/32/32/32/32/32/32/32/32",
                    "jobs=31/31/32/32/32/32/32/32/32/32/31/31")
        text = edit(text, '    debugf("' + parent["PLAN"] + '\\n");', r'''
    debugf("SDOV,RANGE_PLAN,g=min(8;10-d),r=6-d,tail=10-d,prefix_ack=1424,tail_ack=2448\n");
    debugf("SDOV,TABLE_PLAN,a=old,b=new,release=r,permanent_slot=8,permanent_cart=0x02e60000\n");
    for (unsigned i = 0; i < sizeof(layouts) / sizeof(layouts[0]); ++i) {
        const table_layout *shape = &layouts[i];
        char owners[3 * EARLY_JOBS];
        for (unsigned slot = 0; slot < EARLY_JOBS; ++slot) {
            const unsigned owner = shape->owners[slot];
            owners[3 * slot] = 'A' + owner / 4;
            owners[3 * slot + 1] = '0' + owner % 4;
            owners[3 * slot + 2] = slot + 1 == EARLY_JOBS ? '\0' : '/';
        }
        debugf("SDOV,TABLE_LAYOUT,depths=%u,code=%u,fold=%u,step=%u,layer=%u,owners=%s,permanent=%s\n",
               shape->label, shape->code, shape->fold, shape->step, shape->layer, owners,
               shape->permanent ? "B0" : "none");
    }'''.lstrip("\n"))
        return text
    if name != "q8_sd_chain.inc":
        return text
    text = edit(text, "    return bundles[0].lba - early_offsets[0] + early_offsets[slot];", """    const unsigned owner = slot_owner(slot);
    return bundles[(owner / 4) & 1].lba + (owner % 4) * EARLY_SECTORS;""")
    text = edit(text, "for (unsigned i = 0; ok && i < EARLY_JOBS; ++i) {\n        UINT got;",
                "for (unsigned i = 0; ok && i <= EARLY_JOBS; ++i) {\n        UINT got;")
    text = edit(text, "early_offsets[i] * SECTOR_BYTES", "owner_sector(slot_owner(i)) * SECTOR_BYTES")
    text = edit(text, "static bool landing_check(", (HERE / "permanent.inc").read_text() + "\nstatic bool landing_check(")
    text = edit(text, "malloc(EARLY_JOBS * PI_PAGE)", "malloc((EARLY_JOBS + 1) * PI_PAGE)")
    text = edit(text, "    free_uncached(allocation);\n    free(pages);",
                "    ok = ok && permanent_check(name, prefill, slab, pages + EARLY_JOBS * PI_PAGE);\n"
                "    free_uncached(allocation);\n    free(pages);")
    text = edit(text, "handoff_begin(handoff_receipt *h, char policy)", "handoff_begin(handoff_receipt *h, const uint8_t *policy)")
    text = edit(text, "    disable_interrupts();\n#ifdef SDOV_CHAIN_RESIDENT",
                "    const uint8_t *table = name[0] == 'a' ? choice_masks : new_masks;\n"
                "    disable_interrupts();\n#ifdef SDOV_CHAIN_RESIDENT")
    text = edit(text, "handoff_begin(&handoff, 't')", "handoff_begin(&handoff, table)")
    text = edit(text, """        if ((e->kind == PI_EXPERT || e->kind == PI_LOOKAHEAD) &&
            e->offset >= EARLY_CART && e->offset < EARLY_END) {
            const unsigned slot = (e->offset - EARLY_CART) / PI_PAGE;
            const unsigned logical = early_page[slot] * PI_PAGE + (e->offset - EARLY_CART) % PI_PAGE;""",
                """        const bool permanent = e->offset >= PERMANENT_CART && e->offset < PERMANENT_CART + PI_PAGE;
        if ((e->kind == PI_EXPERT || e->kind == PI_LOOKAHEAD) &&
            (permanent || (e->offset >= EARLY_CART && e->offset < EARLY_END))) {
            const unsigned slot = permanent ? PERMANENT_SLOT : (e->offset - EARLY_CART) / PI_PAGE;
            const unsigned logical = (slot_owner(slot) % 4) * PI_PAGE + e->offset % PI_PAGE;""")
    text = edit(text, """    for (unsigned i = 0; i < EARLY_JOBS; ++i)
        debugf("SDOV,HANDOFF_PAGE,slot=%u,file_sector=%u,lba=%lu,cart=0x%08x,sectors=256\\n",
               i, early_offsets[i], (unsigned long)early_lba(i), early_cart(i));""", r'''    for (unsigned shape = 0; shape < sizeof(layouts) / sizeof(layouts[0]); ++shape) {
        use_layout(shape);
        for (unsigned i = 0; i < EARLY_JOBS; ++i) {
            unsigned owner = slot_owner(i);
            debugf("SDOV,HANDOFF_PAGE,layout=%u,slot=%u,owner=%c%u,file_sector=%u,lba=%lu,cart=0x%08x,sectors=256\n",
                   layout->label, i, 'A' + owner / 4, owner % 4, owner_sector(owner),
                   (unsigned long)early_lba(i), early_cart(i));
        }
    }''')
    return edit(text, "        range_release = names[i][0] == 'r';",
                "        use_layout((i < 6 ? i : 11 - i) / 2);")


depth["handoff"] = handoff
rank["host"] = host
prefix["overlay"] = overlay

# This guest's linked rsp_wait occupies sets through 0x15e0.
parent_makefile = rank["base"]["makefile"]
rank["base"]["makefile"] = lambda: edit(parent_makefile(), "q8_clear_index=0x1400", "q8_clear_index=0x1600")

if __name__ == "__main__":
    if sys.argv[1] == "verify-new-table":
        frozen = json.loads(Path(sys.argv[2]).read_text())["masks"]
        linked_input = (HERE / "new_masks.inc").read_text().split("*/", 1)[1].strip().rstrip(",")
        assert len(frozen) == 625 and json.loads("[" + linked_input + "]") == frozen
        print("All 625 new entries match the frozen schedule")
    else:
        for old, new in (("q8_sd_range", "q8_sd_table"), ("SD Range", "SD Table"), ("sdrange27", "sdtable27")):
            entry = entry.replace(old, new)
        exec(compile("if True:" + entry, BASE, "exec"), parent)
