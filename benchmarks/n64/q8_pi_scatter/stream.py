#!/usr/bin/env python3
"""Derive the scatter fixture from the immutable projection guest."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ACCEPTED = "95757760a"
PARENT_DIR = "benchmarks/n64/q8_pi_projection"
ARMS = "u0/s1/s2/u3/u4/s5/s6/u7"


def accepted(file):
    return subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"{ACCEPTED}:{PARENT_DIR}/{file}"], text=True
    )


class AcceptedFiles:
    def __truediv__(self, name):
        return self.Input(name)

    class Input:
        def __init__(self, name):
            self.name = name

        def read_text(self):
            return accepted(self.name)


parent = {"__name__": "accepted_projection", "__file__": __file__}
exec(compile(accepted("stream.py"), f"{PARENT_DIR}/stream.py", "exec"), parent)
parent["HERE"] = AcceptedFiles()
replace = parent["replace"]
projection_head = parent["projection_head"]


def between(text, start, finish, new):
    lo = text.index(start)
    hi = text.index(finish, lo)
    return text[:lo] + new + text[hi:]


def scatter_head(text):
    text = projection_head(text)
    text = replace(text, "a0/b1/b2/a3", ARMS)
    text = replace(text, '#ifdef __mips__\n#include <fatfs/ff.h>',
                   (HERE / "plan.inc").read_text() + '\n#ifdef __mips__\n#include <fatfs/ff.h>')
    text = replace(text, "order=adjusted/adjusted/adjusted/adjusted",
                   "order=adjusted/adjusted/adjusted/adjusted/adjusted/adjusted/adjusted/adjusted")
    text = replace(text, "        PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED,",
                   "        PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED,\n"
                   "        PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED,")
    text = replace(text, "#ifdef __mips__\n    const char *projection_reason", r'''    REPORT("PROJ,SCATTER_PLAN,file_first=1792,file_end=17920,sectors=256,control=0x0b,record=01011010\n");
#ifdef __mips__
    const char *projection_reason''')
    text = replace(text, "bool plan_ok = projection_host_plan();",
                   "bool plan_ok = projection_host_plan() && scatter_host();")
    text = replace(text, "bool cross = pass == 1 || pass == 2;", "bool cross = true;")
    text = replace(text, "!projection_prime(cross)", "!projection_prime(pass)")
    text = replace(text, "projection_before(cross, profile.data)", "projection_before(pass, profile.data)")
    text = replace(text, "static bool projection_stop(void)",
                   (HERE / "watch.inc").read_text() + "\nstatic bool projection_stop(void)")
    text = replace(text, "    if (!projection_armed)\n        return true;",
                   "    if (!projection_armed)\n        return scatter_disarm();")
    text = replace(text, "    wait_ticks(TICKS_FROM_MS(5));\n    return true;",
                   "    wait_ticks(TICKS_FROM_MS(5));\n    return scatter_disarm();")
    text = replace(text, "    projection_slab = slab + 2048;",
                   "    projection_slab = slab + 2048;\n    scatter_page = malloc(PROJ_PAGE);\n"
                   '    if (!scatter_page)\n        return "scatter_alloc";')
    text = replace(text, "static const char *projection_init(void)",
                   "static uint8_t *scatter_page;\n\nstatic const char *projection_init(void)")
    media = (HERE / "media.inc").read_text().replace("static uint8_t *scatter_page;\n", "")
    text = between(text, "static bool projection_check_media(", "static bool projection_publish(", media + """
static bool projection_check_media(bool initial, bool cross)
{
    for (unsigned i = 0; i < 3; ++i)
        if (!projection_readback(projection_sentinels[i], projection_guards[i],
                                 sizeof(projection_guards[i]), NULL))
            return false;
    if (cross && !scatter_prepare_media(false))
        return false;
    for (unsigned i = 0; i < PROJ_POST; ++i)
        if (!projection_readback(PROJ_LANDING + i * PROJ_PAGE,
                                 projection_oracle[(i + initial) % 8], PROJ_PAGE, NULL))
            return false;
    return true;
}

""")
    text = between(text, "static bool projection_prime(", "static bool projection_after(",
                   (HERE / "cross.inc").read_text() + "\n")
    text = replace(text, "(cross && !projection_wait(&p->cross)))",
                   "(cross && (!projection_wait(&p->cross) || !scatter_snapshot())))")
    text = replace(text, "bool bytes = ok && projection_check_media(false, cross);\n    ok &= matched && bytes;",
                   "bool watch = scatter_dump();\n    bool bytes = ok && projection_check_media(false, cross);\n"
                   "    ok &= matched && bytes && watch;")
    text = replace(text, "projection_page(projection_lba, projection_prior_donor[slot],\n"
                         "                                               PROJ_REPLACE, slot));",
                   "(projection_desc){.lba = scatter_prior_lba[slot],\n"
                   "                                                 .cart = PROJ_REPLACE + slot * PROJ_PAGE});")
    text = replace(text, '        projection_report_list(pass, "cross", &p->cross);', r'''        REPORT("PROJ,ORDER,pass=%u,policy=%c,lo=%lu,hi=%lu\n", pass, scatter_policies[pass],
               (unsigned long)scatter_receipt.order.lo, (unsigned long)scatter_receipt.order.hi);
        projection_report_list(pass, "cross", &p->cross);''')
    text = replace(text, "unsigned word = projection_state.jobs[i], slot = word & 63;",
                   "unsigned word = scatter_jobs[i].word, slot = word & 63;")
    text = replace(text, "projection_page(projection_lba, i, PROJ_REPLACE, slot));",
                   "(projection_desc){.lba = projection_lba + scatter_sector(scatter_jobs[i].rank),\n"
                   "                                                     .cart = PROJ_REPLACE + slot * PROJ_PAGE});")
    text = replace(text, '    REPORT("PROJ,CHECK,', '    scatter_report_watch(pass, watch);\n    REPORT("PROJ,CHECK,')
    text = replace(text, "pass, cross ? 'b' : 'a', pass,", "pass, scatter_policies[pass], pass,")
    return text


parent["projection_head"] = scatter_head


def expand(revision, path):
    text = parent["expand"](revision, path)
    if path == f"{parent['BASE']}/q8_block_test.c":
        text = replace(text, '"q8_pi_projection"', '"q8_pi_scatter"')
    return text


def run_parent(file):
    text = accepted(file).replace("q8_pi_projection", "q8_pi_scatter")
    if file == "build.py":
        text = text.replace("from stream import", "from __main__ import")
        text = text.replace("rsp-q8-pi-projection-20261227", "rsp-q8-pi-scatter-20261227")
        text = text.replace("q8proj27", "q8scatter27").replace("T64 Q8 Projection", "T64 Q8 Scatter")
        text = text.replace('default="0xa0"', 'default="0x1c20"')
    else:
        text = text.replace('b"q8proj27"', 'b"q8scatter27"')
        text = text.replace("a0/b1/b2/a3", ARMS).replace("range(4)", "range(8)")
        text = text.replace("adjusted/adjusted/adjusted/adjusted", "/".join(["adjusted"] * 8))
        text = text.replace("4 adjusted resident sweeps, 1784 PI pieces, 784 probes, 128000 exact logits",
                            "8 adjusted resident sweeps, 3568 PI pieces, 1568 probes, 256000 exact logits")
        text = replace(text, '    if host:\n        assert data["PROJ", "HOST_PLAN"]', '''    assert data["PROJ", "SCATTER_PLAN"] == [{
        "file_first": "1792", "file_end": "17920", "sectors": "256",
        "control": "0x0b", "record": "01011010",
    }]
    if host:
        assert data["PROJ", "HOST_PLAN"]''')
    exec(compile(text, f"{PARENT_DIR}/{file}", "exec"), {"__name__": "__main__", "__file__": __file__})


BASE = parent["BASE"]
PROJECTION = parent["PROJECTION"]
git_source = parent["git_source"]
if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(expand(PROJECTION, f"{BASE}/q8_block_test.c"))
    elif sys.argv[1] in ("build", "verify"):
        run_parent(sys.argv.pop(1) + ".py")
    else:
        raise SystemExit("use build or verify")
