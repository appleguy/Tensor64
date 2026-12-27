"""Build the rank treatment over the immutable handoff guest."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REV = "c3070ee07"
BASE = "benchmarks/n64/q8_sd_handoff/"
ARMS = ["discard0", "stack1", "split2", "late3", "hit4",
        "hit5", "late6", "split7", "stack8", "discard9"]
MASKS = [0, 5, 3, 10, 15, 15, 10, 3, 5, 0]


def accepted(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{REV}:{BASE}{name}"], cwd=HERE, text=True
    )


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected accepted source at {old!r}")
    return text.replace(old, new)


class Inputs:
    def __fspath__(self):
        return str(HERE)

    __str__ = __fspath__

    def __truediv__(self, name):
        return Input(name)


class Input:
    def __init__(self, name):
        self.name = name

    def read_text(self):
        text = accepted(self.name)
        if self.name == "early.inc":
            text = edit(text, "prefill || handoff_mode == COLD", "prefill")
            return edit(text, "handoff_mode == HIT && h->ready", "h->ready")
        if self.name == "host.inc":
            return host(text)
        if self.name != "handoff.h":
            return text
        start = text.index("enum handoff_mode")
        end = text.index("static unsigned sd_sector", start)
        masks = ", ".join(map(str, MASKS))
        return text[:start] + f"static const unsigned rank_masks[] = {{{masks}}};\n" + """static unsigned rank_mask;
static bool hot_ready;

static unsigned early_jobs(void)
{
    return EARLY_JOBS;
}

static unsigned hot_pages(unsigned ordinal)
{
    if (ordinal >= 2)
        return 0;
    return ((rank_mask >> ordinal) & 1u) + ((rank_mask >> (ordinal + 2)) & 1u);
}

static unsigned hot_sectors(unsigned ordinal)
{
    return hot_pages(ordinal) * EARLY_SECTORS;
}

static unsigned job_base(unsigned ordinal)
{
    return early_jobs() + ordinal * K144_JOBS
        - (ordinal > 0 ? hot_pages(0) : 0)
        - (ordinal > 1 ? hot_pages(1) : 0);
}

""" + text[end:]


def host(text):
    text = edit(text, "static const unsigned bases[][5] = {{0,10,20,30,40},{8,18,28,38,48},{8,16,24,34,44}};",
                """static const unsigned bases[][5] = {
        {8,18,28,38,48}, {8,16,26,36,46}, {8,17,26,36,46}, {8,18,26,36,46}, {8,16,24,34,44},
    };""")
    text = edit(text, "sizeof(handoff_modes) / sizeof(handoff_modes[0])",
                "sizeof(rank_masks) / sizeof(rank_masks[0])")
    text = edit(text, """        handoff_mode = handoff_modes[arm];
        hot_ready = handoff_mode == HIT;
        assert(!hot_ready || pi_source(2, 0) == CART_SCRATCH);""", """        unsigned treatment = arm < 5 ? arm : 9 - arm;
        rank_mask = rank_masks[arm];
        unsigned used = 0;
        hot_ready = false;
        for (unsigned e = 0; e < DUO_BUNDLES; ++e)
            assert(pi_source(e, 0) == CART_SCRATCH);
        hot_ready = true;""")
    text = edit(text, "base(e) == bases[handoff_mode][e]", "base(e) == bases[treatment][e]")
    text = edit(text, "bool routed = hot_ready && e < 2 && off < 2 * PI_PAGE;",
                """bool routed = cart >= EARLY_CART && cart < EARLY_END;
                    if (routed) {
                        assert(e < 2);
                        used |= 1u << ((cart - EARLY_CART) / PI_PAGE);
                    }
                    assert(routed == (off < hot_sectors(e) * SECTOR_BYTES));""")
    text = edit(text, "assert(release_jobs(e, head, 1424, next) == prefix);",
                """assert(release_jobs(e, head, 1424, next) == prefix);
                assert(prefix == 6 - hot_pages(e + 1));
                assert(sd_sector(e + 1, prefix) == 1424);""")
    text = edit(text, "assert(pi == 148);", """assert(pi == 148);
        assert(used == rank_mask);
        assert(used == ((const unsigned[]){0, 5, 3, 10, 15})[treatment]);""")
    return edit(text, "arms=6,terminals=40/48/44/44/48/40",
                "arms=10,terminals=48/46/46/46/44/44/46/46/46/48")


base = {"__name__": "accepted_handoff", "__file__": str(HERE / "stream.py")}
exec(compile(accepted("stream.py"), BASE + "stream.py", "exec"), base)
base["HERE"] = Inputs()
prefix = base["prefix"]
original_overlay = prefix["overlay"]


def overlay(name, text):
    text = original_overlay(name, text)
    if name == "q8_sd_overlap.c":
        text = edit(text, "cold0/discard1/hit2/hit3/discard4/cold5", "/".join(ARMS))
        text = edit(text, "jobs=40/40/36/36/40/40", "jobs=" + "/".join(str(40 - m.bit_count()) for m in MASKS))
        text = edit(text, "early_jobs=0/8/8/8/8/0", "early_jobs=8/8/8/8/8/8/8/8/8/8")
        text = edit(text, "router=2252109\\n\");",
                    'router=2252109\\n");\n    debugf("SDOV,RANK_PLAN,used=' +
                    "/".join(map(str, MASKS)) + '\\n");')
        return edit(text, '"q8_sd_handoff"', '"q8_sd_rank"')
    if name == "q8_sd_chain.inc":
        text = edit(text, '"cold0", "discard1", "hit2", "hit3", "discard4", "cold5"',
                    ", ".join(f'"{arm}"' for arm in ARMS))
        text = edit(text, "sizeof(handoff_modes) / sizeof(handoff_modes[0])",
                    "sizeof(rank_masks) / sizeof(rank_masks[0])")
        return edit(text, "handoff_mode = handoff_modes[i];", "rank_mask = rank_masks[i];")
    return text


prefix["overlay"] = overlay


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        script = edit(accepted("build.sh"), "q8_sd_handoff.z64", "q8_sd_rank.z64")
        subprocess.run(["bash", "-c", script, "rank", *sys.argv[2:]], cwd=HERE, check=True)
    elif cmd == "makefile":
        print(base["makefile"]().replace("q8_sd_handoff", "q8_sd_rank")
              .replace("T64 Q8 SD Handoff", "T64 Q8 SD Rank").replace("sdhandoff27", "sdrank27"), end="")
    elif cmd == "early-period":
        sys.stdout.buffer.write(base["window"]["fixture"]())
    elif cmd == "verify":
        rom = Path(sys.argv[2]).read_bytes()
        ns = {"__name__": "accepted_payload"}
        exec(prefix["source"]("q8_pi_capture/payload.py"), ns)
        payload = bytes(ns["payload"]())
        assert rom[0x60000:0x60000 + len(payload)] == payload
        assert rom[0x80000:0x6e0000] == base["window"]["fixture"]()
        assert all(tag in rom for tag in (b"sdrank27", b"T64STATUS1", b"T64WORK1"))
        print("Both accepted payloads match byte-for-byte and rank status tags are present")
    else:
        sys.stdout.write(prefix["source"](cmd))
