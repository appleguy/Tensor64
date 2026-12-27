#!/usr/bin/env python3
"""Stream the accepted rank-choice guest with matched successor release gates."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PARENT = "5d81566fb"
DIRECTORY = "benchmarks/n64/q8_sd_choice/"


def accepted(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{PARENT}:{DIRECTORY}{name}"], cwd=HERE, text=True
    )


class AcceptedInputs:
    def __fspath__(self):
        return str(HERE)

    def __truediv__(self, name):
        return self.Input(name)

    class Input:
        def __init__(self, name):
            self.name = name

        def read_text(self):
            return accepted(self.name)


source, entry = accepted("stream.py").rsplit('if __name__ == "__main__":', 1)
choice = {"__name__": "accepted_choice", "__file__": __file__}
exec(compile(source, DIRECTORY + "stream.py", "exec"), choice)
choice["HERE"] = AcceptedInputs()
rank, depth, prefix, edit = (choice[name] for name in ("rank", "depth", "prefix", "edit"))
parent_handoff, parent_host, parent_overlay = depth["handoff"], rank["host"], prefix["overlay"]

ARMS = ["g43_0", "r43_1", "g32_2", "r32_3", "g33_4", "r33_5",
        "r33_6", "g33_7", "r32_8", "g32_9", "r43_10", "g43_11"]
MASKS = [127, 127, 31, 31, 63, 63, 63, 63, 31, 31, 127, 127]
rank.update(ARMS=ARMS, MASKS=MASKS)
PLAN = "SDOV,RANGE_PLAN,g=min(8;10-d),r=6-d,tail=10-d,prefix_ack=1424,tail_ack=2448"
EVENT_STORAGE = """static event events[RECORD_CAPACITY];
enum { RANGE_RECORD_CAPACITY = 32768 };
static event *range_extra_events;
_Static_assert(RECORD_CAPACITY == 4096, "range event layout");

static inline event *range_event(unsigned index)
{
    return index < RECORD_CAPACITY ? &events[index]
                                   : &range_extra_events[index - RECORD_CAPACITY];
}
"""


def handoff(text):
    text = parent_handoff(text)
    text = edit(text, "static unsigned rank_mask;", "static unsigned rank_mask;\nstatic bool range_release;")
    return edit(text, """    if (posted == prefix)
        return ack == EXTENT_SECTORS ? 4 : 0;
    const unsigned base = job_base(expert);
    const unsigned jobs = job_base(expert + 1) - base;
    if (!posted && next == expert + 1 && observed >= base + (jobs < 8 ? jobs : 8) && ack >= 1424)
        return prefix;""", """    if (next != expert && next != expert + 1)
        return 0;
    if (posted == prefix)
        /* next's global base is the predecessor's exclusive terminal HEAD. */
        return observed >= job_base(next) && ack == EXTENT_SECTORS ? 4 : 0;
    const unsigned base = job_base(expert);
    const unsigned jobs = job_base(expert + 1) - base;
    /* Four terminal jobs write offsets at and above 1424 in both arms. */
    const unsigned need = range_release ? jobs - 4 : (jobs < 8 ? jobs : 8);
    if (!posted && next == expert + 1 && observed >= base + need && ack >= 1424)
        return prefix;""")


def host(text):
    text = parent_host(text)
    text = edit(text, """        {8,15,22,32,42}, {8,15,22,32,42}, {8,15,22,32,42},
        {8,14,21,31,41}, {8,14,21,31,41}, {8,14,21,31,41},""", """        {8,14,21,31,41}, {8,14,21,31,41}, {8,15,23,33,43},
        {8,15,23,33,43}, {8,15,22,32,42}, {8,15,22,32,42},""")
    text = edit(text, "        rank_mask = rank_masks[arm];",
                "        rank_mask = rank_masks[arm];\n        range_release = (treatment & 1) != 0;")
    text = edit(text, """        assert(code == (treatment < 3 ? 450 : 575));
        assert(selected_ranks('t', code) == 14);""", """        assert(code == ((const unsigned[]){575, 425, 450})[treatment / 2]);
        assert(hot_sectors(0) == ((const unsigned[]){1024, 768, 768})[treatment / 2]);
        assert(hot_sectors(1) == ((const unsigned[]){768, 512, 768})[treatment / 2]);
        assert(selected_ranks('t', code) == ((const unsigned[]){14, 12, 14})[treatment / 2]);""")
    text = edit(text, "{63, 63, 63, 127, 127, 127}", "{127, 127, 31, 31, 63, 63}")
    text = edit(text, """                const unsigned next = job_base(e + 1), head = jobs < 8 ? next : job_base(e) + 8;
                const unsigned prefix = job_base(e + 2) - next - 4;
                assert(!release_jobs(e, head - 1, 1424, next));
                assert(!release_jobs(e, head, 1423, next));
                assert(release_jobs(e, head, 1424, next) == prefix);
                assert(prefix == 6 - hot_pages(e + 1));
                assert(sd_sector(e + 1, prefix) == 1424);
                assert(!release_jobs(e, head, 2447, next + prefix));
                assert(release_jobs(e, head, 2448, next + prefix) == 4);""", """                const unsigned base = job_base(e), next = job_base(e + 1);
                const unsigned prefix = 6 - hot_pages(e + 1);
                const unsigned need = base + (range_release ? 6 - hot_pages(e) :
                                              (jobs < 8 ? jobs : 8));
                assert(prefix == job_base(e + 2) - next - 4);
                assert(sd_sector(e, jobs - 4) == 1424);
                assert(sd_sector(e + 1, prefix) == 1424);
                assert(sd_sector(e + 1, prefix + 4) == 2448);
                for (unsigned head = base; head <= next + prefix; ++head) {
                    assert(!release_jobs(e, head, 1423, next));
                    assert(release_jobs(e, head, 1424, next) == (head >= need ? prefix : 0));
                    assert(!release_jobs(e, head, 2447, next + prefix));
                    assert(release_jobs(e, head, 2448, next + prefix) == (head >= next ? 4u : 0u));
                    /* The same predicate holds when the loop enters the next rank. */
                    assert(release_jobs(e + 1, head, 2448, next + prefix) == (head >= next ? 4u : 0u));
                }""")
    text = edit(text, "codes=450/575,ranks=14/14", "codes=575/425/450,ranks=14/12/14")
    text = edit(text, "terminals=42/42/42/41/41/41/41/41/41/42/42/42",
                "terminals=41/41/43/43/42/42/42/42/43/43/41/41")
    return edit(text, '    puts("SDOV,HOST_HANDOFF,',
                '    puts("SDOV,HOST_RANGE,arms=12,handoffs=36,thresholds=both,tail=full,ok=1");\n'
                '    puts("SDOV,HOST_HANDOFF,')


def overlay(name, text):
    text = parent_overlay(name, text)
    if name in ("q8_sd_overlap.c", "q8_sd_duo.inc", "q8_sd_chain.inc"):
        text = re.sub(r"&events\[([^\]\n]+)\]", r"range_event(\1)", text)
        text = re.sub(r"\bevents\[(?!RECORD_CAPACITY\])([^\]\n]+)\]", r"(*range_event(\1))", text)
    if name == "q8_sd_overlap.c":
        text = edit(text, '"q8_sd_choice"', '"q8_sd_range"')
        text = edit(text, "static event events[RECORD_CAPACITY];", EVENT_STORAGE.rstrip())
        text = edit(text, "if (r->used == RECORD_CAPACITY)", "if (r->used == RANGE_RECORD_CAPACITY)")
        mask_row = '    debugf("SDOV,RANK_PLAN,used=' + "/".join(map(str, MASKS)) + '\\n");'
        return edit(text, mask_row, mask_row + f'\n    debugf("{PLAN}\\n");')
    if name == "q8_sd_chain.inc":
        text = edit(text, "        ++*cases;\n#ifdef SDOV_CHAIN_SLOTS", """        /* Allocate after prefill, with the display and demand slots already live. */
        range_extra_events = malloc((RANGE_RECORD_CAPACITY - RECORD_CAPACITY) * sizeof(event));
        if (!range_extra_events) {
            chain_free_destinations(count);
            debugf("SDOV,CHAIN_BUFFER_ERROR,case=%s,reason=rdram_allocation\\n", names[i]);
            return 1;
        }
        ++*cases;
#ifdef SDOV_CHAIN_SLOTS""")
        text = edit(text, "        chain_free_destinations(count);\n#elif defined(SDOV_CHAIN_WATCH)",
                    "        free(range_extra_events);\n        range_extra_events = NULL;\n"
                    "        chain_free_destinations(count);\n#elif defined(SDOV_CHAIN_WATCH)")
        text = edit(text, "        rank_mask = rank_masks[i];",
                    "        rank_mask = rank_masks[i];\n        range_release = names[i][0] == 'r';")
        return edit(text, "handoff_begin(&handoff, name[0])", "handoff_begin(&handoff, 't')")
    return text


depth["handoff"] = handoff
rank["host"] = host
prefix["overlay"] = overlay

if __name__ == "__main__":
    depth["main"] = depth["main"].replace("q8_sd_rank", "q8_sd_range")
    depth["main"] = depth["main"].replace("T64 Q8 SD Rank", "T64 Q8 SD Range")
    depth["main"] = depth["main"].replace("sdrank27", "sdrange27")
    # Preserve the inherited build and verification CLI while setting the new identity.
    entry = entry.replace("q8_sd_choice", "q8_sd_range").replace("T64 Q8 SD Choice", "T64 Q8 SD Range")
    entry = entry.replace("sdchoice27", "sdrange27")
    exec(compile("if True:" + entry, DIRECTORY + "stream.py", "exec"), choice)
