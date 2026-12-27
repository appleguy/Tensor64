"""Feedback benchmark over the immutable .45.9.2 window guest."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REV = "7c2b246d0e23b04d94d04797422efafa09bf8ad8"
BASE = "benchmarks/n64/q8_pi_sd_window/"
TARGET = "q8_pi_sd_feedback"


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

    def __truediv__(self, name):
        return Input(name)


class Input:
    def __init__(self, name):
        self.name = name

    def read_text(self):
        name = self.name
        text = accepted(name)
        if name == "window.h":
            start = text.index("static const window_arm arms[]")
            text = text[:start] + text[text.index("static const window_page pages", start):]
            text = edit(text, "return SD_END - arm->jobs * PAGE_BYTES;",
                        "(void)arm;\n    return SD_END - MIX_JOBS * PAGE_BYTES;")
            text = edit(text, "arms=c7_0/r7_1/j7_2/j8_3/r8_4/c8_5/c8_6/r8_7/j8_8/j7_9/r7_10/c7_11,",
                        "arms=w00..w31,")
            text = edit(text, "jobs=7/8", "jobs=1..8")
            text = text.replace("2252109", "2150000")
            return text + (HERE / "feedback.h").read_text()
        if name == "readback.inc":
            text = edit(text, "job < arm->jobs", "job < MIX_JOBS")
            return edit(text, "const uint8_t *want = prefill ?", "const uint8_t *want = (prefill || job >= arm->jobs) ?")
        if name == "run.inc":
            return run(text)
        if name == "host.inc":
            return (HERE / "host.inc").read_text()
        return text


def run(text):
    text = edit(text, "pi_arena[2048 + BANDS * PI_STRIDE];",
                'pi_arena[2048 + BANDS * PI_STRIDE] __attribute__((section(".pi_arena")));')
    text = edit(text, """static bool run_arm(unsigned pass)
{
    const window_arm *arm = &arms[pass];""", """static bool run_arm(unsigned pass, unsigned block, unsigned position, feedback_state *state)
{
    char label[4];
    snprintf(label, sizeof(label), "w%02u", pass);
    const window_arm selected = feedback_arm(label, position, state->n);
    const window_arm *arm = &selected;
    feedback_receipt feedback = {.in = *state, .adapt = adaptive(block)};""")
    text = text.replace("arm->jobs * PAGE_BYTES", "MIX_JOBS * PAGE_BYTES")
    text = edit(text, "mixed_end(&mixed, demand_ok)", "mixed_end(&mixed, demand_ok, &feedback)")
    text = edit(text, "    return ok;\n}\n\nint main", r'''    REPORT("MIX,FEEDBACK,case=%s,block=%u,position=%u,policy=%s,clean=%u,issued=%u,ready=%u,"
           "decision_lo=%lu,decision_hi=%lu,next_n=%u,next_clean=%u,ok=%d\n",
           name, block, position, feedback.adapt ? "ready4" : "fixed8", feedback.in.clean,
           feedback.in.n, feedback.ready, (unsigned long)feedback.lo, (unsigned long)feedback.hi,
           feedback.next.n, feedback.next.clean, feedback.ok);
    if (ok && feedback.ok)
        *state = feedback.next;
    return ok && feedback.ok;
}

int main''')
    text = edit(text, '"q8_pi_sd_window"', '"q8_pi_sd_feedback"')
    text = edit(text, "    window_plan();", r'''    window_plan();
    REPORT("MIX,FEEDBACK_PLAN,blocks=fixed8/ready4/ready4/fixed8,sequence=jjjjcccj,"
           "windows=32,initial=8,clean=0,probe=4,cart=0x03700000\n");''')
    return edit(text, """        for (unsigned i = 0; i < sizeof(arms) / sizeof(arms[0]); ++i) {
            bool ok = run_arm(i);
            cases += ok;
            errors += !ok;
            if (!ok)
                break;
        }""", """        for (unsigned block = 0; block < BLOCKS && !errors; ++block) {
            feedback_state state = {MIX_JOBS, 0};
            for (unsigned pos = 0; pos < WINDOWS_PER_BLOCK; ++pos) {
                bool ok = run_arm(block * WINDOWS_PER_BLOCK + pos, block, pos, &state);
                cases += ok;
                errors += !ok;
                if (!ok)
                    break;
            }
        }""")


base = {"__name__": "accepted_window", "__file__": str(HERE / "stream.py")}
exec(compile(accepted("stream.py"), BASE + "stream.py", "exec"), base)
base["HERE"] = Inputs()
old_transport = base["transport"]


def transport(text):
    text = old_transport(text)
    text = edit(text, "mixed_end(mix_case *m, bool ok)",
                "mixed_end(mix_case *m, bool ok, feedback_receipt *feedback)")
    return edit(text, "    m->end = count_read();",
                """    if (ok && m->kept && m->visits[0].index == 0)
        measure_feedback(feedback, (m->visits[0].raw >> 16) & 63u);
    else
        ok = false;
    m->end = count_read();""")


base["transport"] = transport


def makefile():
    text = accepted("Makefile").replace("q8_pi_sd_window", TARGET)
    text = text.replace("T64 Q8 PI SD Window", "T64 Q8 SD Feedback").replace("q8win27", "q8feedback27")
    text = edit(text, f"obj/{TARGET}.elf: LDFLAGS", r'''obj/feedback.ld: $(N64_LIBDIR)/n64.ld
	python3 -c 'import sys; s=open(sys.argv[1]).read(); k="    .bss : {"; assert s.count(k)==1; print(s.replace(k, "    .pi_arena 0x8003a800 (NOLOAD) : { KEEP(*(.pi_arena)) }\n" + k))' $< >$@

q8_pi_sd_feedback.z64: N64_LDFLAGS := $(subst -Tn64.ld,-Tobj/feedback.ld,$(N64_LDFLAGS))
obj/q8_pi_sd_feedback.elf: LDFLAGS''')
    return edit(text, "obj/t64_status_romfs_text.o\nq8_pi_sd_feedback.z64:",
                "obj/t64_status_romfs_text.o obj/feedback.ld\nq8_pi_sd_feedback.z64:")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        script = edit(accepted("build.sh"), "rules=$(<Makefile)", "rules=$(python3 stream.py makefile)")
        script = edit(script, "compile guest q8_pi_sd_window.z64", """"${runner[@]}" bash -ec '
    export TMPDIR="$PWD/obj"
    make -B -f <(printf "%s\\n" "$1") q8_pi_sd_feedback.z64
' feedback "$rules"
""")
        subprocess.run(["bash", "-c", script, TARGET, *sys.argv[2:]], cwd=HERE, check=True)
    elif cmd == "guest":
        base["guest"]()
    elif cmd == "period":
        sys.stdout.buffer.write(base["fixture"]())
    elif cmd == "makefile":
        print(makefile(), end="")
    elif cmd == "verify":
        rom = Path(sys.argv[2]).read_bytes()
        assert len(rom) == 0x6e0000 and rom[0x80000:] == base["fixture"]()
        assert all(tag in rom for tag in (b"q8feedback27", b"T64STATUS1", b"T64WORK1"))
        print("Accepted PI payload byte-identical and feedback status tags present")
    else:
        sys.stdout.write(base["source"](cmd))
