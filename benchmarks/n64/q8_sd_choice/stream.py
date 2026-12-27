"""Stream the accepted long-first guest with the frozen rank selection table."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = "benchmarks/n64/q8_sd_long/"

def blob(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"38c6651c7:{BASE}{name}"], cwd=HERE, text=True
    )

source = blob("stream.py").rsplit('if __name__ == "__main__":', 1)[0]
long = {"__name__": "accepted_long", "__file__": __file__}
exec(compile(source, BASE + "stream.py", "exec"), long)
depth = long["depth"]
rank = long["rank"]
rank["ARMS"] = [
    "b33_0", "r33_1", "t33_2", "b43_3", "r43_4", "t43_5",
    "t43_6", "r43_7", "b43_8", "t33_9", "r33_10", "b33_11",
]
rank["MASKS"] = [63, 63, 63, 127, 127, 127, 127, 127, 127, 63, 63, 63]
prefix = long["prefix"]
edit = long["edit"]
parent_overlay = prefix["overlay"]
parent_host = rank["host"]

def handoff(text):
    carry = edit(blob("carry.inc"), "#ifdef __mips__\nstatic bool long_first;\n#endif\n", "")
    choice = edit((HERE / "choice.inc").read_text(), "@MASKS@", (HERE / "choice_masks.inc").read_text().rstrip())
    return long["parent_handoff"](text) + carry + choice

def host(text):
    text = parent_host(text)
    text = edit(text, """        {8,15,22,32,42}, {8,15,22,32,42}, {8,14,21,31,41},
        {8,14,21,31,41}, {8,16,23,33,43}, {8,16,23,33,43},""",
                """        {8,15,22,32,42}, {8,15,22,32,42}, {8,15,22,32,42},
        {8,14,21,31,41}, {8,14,21,31,41}, {8,14,21,31,41},""")
    text = edit(text, "{63, 63, 127, 127, 55, 55}", "{63, 63, 63, 127, 127, 127}")
    text = edit(text, "        hot_ready = true;", """        hot_ready = true;
        const unsigned code = choice_code(hot_pages(0), hot_pages(1), hot_pages(2), hot_pages(3));
        assert(code == (treatment < 3 ? 450 : 575));
        assert(selected_ranks('t', code) == 14);""")
    text = edit(text, "    assert(upper_carries);", """    unsigned checked = 0;
    for (unsigned a = 0; a < 5; ++a)
        for (unsigned b = 0; b < 5; ++b)
            for (unsigned c = 0; c < 5; ++c)
                for (unsigned d = 0; d < 5; ++d) {
                    unsigned code = choice_code(a, b, c, d);
                    assert(code == checked && choice_masks[checked] <= 15);
                    assert(selected_ranks('t', code) == choice_masks[checked++]);
                    assert(selected_ranks('b', code) == 0 && selected_ranks('r', code) == 8);
                }
    assert(checked == 625);
    puts("SDOV,HOST_CHOICE,entries=625,codes=450/575,ranks=14/14,ok=1");
    assert(upper_carries);""")
    return edit(text, "terminals=42/42/41/41/43/43/43/43/41/41/42/42",
                "terminals=42/42/42/41/41/41/41/41/41/42/42/42")

def overlay(name, text):
    text = parent_overlay(name, text)
    if name == "q8_sd_overlap.c":
        return edit(text, '"q8_sd_long"', '"q8_sd_choice"')
    if name == "q8_sd_duo.inc":
        return edit(text, "carry_skip(long_first, low, end - offset)",
                    "carry_skip((carry_ranks >> b) & 1u, low, end - offset)")
    if name == "q8_sd_chain.inc":
        text = edit(text, "        long_first = names[i][0] == 'l';\n", "")
        text = edit(text, "    unsigned router_head, observed, polls, kept;",
                    "    unsigned router_head, observed, polls, kept, choice_code, ranks;\n"
                    "    uint32_t choice_lo, choice_hi;\n    bool choice_done;")
        text = edit(text, "handoff_begin(handoff_receipt *h)", "handoff_begin(handoff_receipt *h, char policy)")
        text = edit(text, "handoff_begin(&handoff)", "handoff_begin(&handoff, name[0])")
        text = edit(text, "    hot_ready = h->ready;", """    hot_ready = h->ready;
    h->choice_lo = stamp();
    __asm__ volatile("" : "+r"(policy) :: "memory");
    unsigned code = choice_code(hot_pages(0), hot_pages(1), hot_pages(2), hot_pages(3));
    unsigned ranks = selected_ranks(policy, code);
    __asm__ volatile("" :: "r"(code), "r"(ranks) : "memory");
    carry_ranks = ranks;
    h->choice_hi = stamp();
    h->choice_code = code;
    h->ranks = ranks;
    h->choice_done = true;""")
        return edit(text, '    debugf("SDOV,HANDOFF_POLLS,', r'''    if (h->choice_done)
        debugf("SDOV,CHOICE,case=%s,code=%u,ranks=%u,lo=%lu,hi=%lu,mask=%u\n", name,
               h->choice_code, h->ranks, (unsigned long)h->choice_lo,
               (unsigned long)h->choice_hi, rank_mask);
    debugf("SDOV,HANDOFF_POLLS,''')
    return text

def verify_table(path):
    masks = json.loads(Path(path).read_text())["masks"]
    encoded = json.loads("[" + (HERE / "choice_masks.inc").read_text().split("*/", 1)[1].strip().rstrip(",") + "]")
    assert len(masks) == 625 and encoded == masks
    print("All 625 generated entries match the frozen input")

depth["handoff"] = handoff
rank["host"] = host
prefix["overlay"] = overlay

if __name__ == "__main__":
    if sys.argv[1] == "verify-table":
        verify_table(sys.argv[2])
    else:
        main = depth["main"].replace("q8_sd_rank", "q8_sd_choice").replace("T64 Q8 SD Rank", "T64 Q8 SD Choice")
        main = main.replace("sdrank27", "sdchoice27").replace('"rank", *sys.argv', '"choice", *sys.argv')
        exec(compile("if True:" + main, BASE + "stream.py", "exec"), rank)
