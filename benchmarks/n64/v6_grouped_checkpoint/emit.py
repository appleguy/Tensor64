"""Build the signed paired split ROM from the existing fixture and consumer."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SPLIT = "v6_split_checkpoint"
PIN = "2ae9edec88fec8178ea6cf47e01f886cf1f57769"
NAME = "v6_grouped_checkpoint"
MAC = "v6-grouped-checkpoint-20261228"
ARMS = "cggccgcggc"


def pinned(directory, rev, name):
    text = subprocess.check_output(
        ["git", "cat-file", "blob", f"{rev}:benchmarks/n64/{directory}/{name}"],
        cwd=HERE, text=True)
    if text != (HERE.parent / directory / name).read_text():
        raise ValueError(f"changed donor {directory}/{name}")
    return text


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"anchor {before[:70]!r}")
    return text.replace(before, after)


def between(text, start, end, replacement):
    a = text.index(start)
    return text[:a] + replacement + text[text.index(end, a):]


def boot(text, prefix, end, extra=""):
    # Strip the whole tuned profile, including its recovery hook. Import just
    # the DOM1 accessor, never the setter or an endpoint constant.
    accessor = text[text.index("#ifndef T64_PI_DOM1"):text.index("static inline uint32_t t64_pi_set")]
    header = accessor + f'\n#define PREFIX "{prefix},"\n' + (HERE/"boot.inc").read_text()
    text = between(text, "#define count_read count", "/* Inserted before the .24.10", header)
    text = between(text, "static pipe_profile profile;", end, extra)
    if any(k in text for k in ("PIPE_C_FAST", "t64_pi_set", "pipe_profile_enter", "0x1fff0040")):
        raise ValueError("profile code survived")
    return text


def compose(kind):
    for name in ("emit.py", "guest.inc", "plan.h", "host.inc"):
        pinned(SPLIT, PIN, name)
    text = subprocess.check_output([sys.executable, "-B", "emit.py", kind],
                                   cwd=HERE.parent/SPLIT, text=True)
    if kind not in ("guest", "host", "rules"):
        return text
    text = text.replace(SPLIT, NAME).replace("T64 V6 Split CP", "T64 V6 Group CP")
    if kind == "rules":
        return text
    text = text.replace("scsccscsscuu", ARMS).replace("V6CP,", "V6GP,")
    if kind == "host":
        return text
    buffers = text[text.index("static volatile uint8_t *pi_destination;"):
                   text.index("static bool close_profile(")]
    text = boot(text, "V6GP", "static bool reserve_destination(", buffers)
    text = between(text, "static void emit_profile(unsigned id, bool ok)\n{\n    debugf(\"V6GP,",
                   "typedef struct {\n    unsigned issue,", "")
    text = once(text, "unsigned probe, terminal,", "unsigned first_idle, second_idle, probe, terminal,")
    text = between(text, "static __attribute__((noinline,noclone)) sample measure(",
                   "static void report_case(", (HERE/"group.inc").read_text()+"\n")
    text = once(text, '    debugf("V6GP,PI,',
                '    debugf("V6GP,IDLE,id=%u,first=%u,second=%u\\n",id,t.first_idle,t.second_idle);\n'
                '    debugf("V6GP,PI,')
    return text.replace("v6splitcp1", "v6gp28").replace("V6 split checkpoint", "V6 grouped checkpoint")


if __name__ == "__main__":
    print(compose(sys.argv[1]), end="")
