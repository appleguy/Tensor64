"""Build the priced fixture over the immutable feedback guest."""
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REV = "ec2f67196"
BASE = "benchmarks/n64/q8_pi_sd_feedback/"

def blob(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{REV}:{BASE}{name}"], cwd=HERE, text=True
    )

source, main = blob("stream.py").split('if __name__ == "__main__":', 1)
accepted = {"__name__": "accepted_feedback", "__file__": __file__}
exec(compile(source, BASE + "stream.py", "exec"), accepted)
edit = accepted["edit"]
base = accepted["base"]
parent_run = accepted["run"]
parent_transport = accepted["transport"]
parent_make = accepted["makefile"]

def run(text):
    text = parent_run(text)
    for name in ("pi_demand", "pi_report"):
        pos = text.index(")", text.index(f"static bool {name}("))
        text = text[:pos] + ", uint32_t target" + text[pos:]
    text = edit(text, "    bool demand_ok = armed", "    uint32_t target = observation_target(position);\n    bool demand_ok = armed")
    text = text.replace("OBSERVE_COUNT", "target")
    text = edit(text, "pi_demand(&schedule, mixed.post.hi)", "pi_demand(&schedule, mixed.post.hi, target)")
    text = edit(text, "pi_report(name, &mixed, &schedule, demand_ok)", "pi_report(name, &mixed, &schedule, demand_ok, target)")
    text = text.replace("q8_pi_sd_feedback", "q8_pi_sd_priced").replace("ready4", "priced")
    text = edit(text, "jjjjcccj", "jjjjjjjjjj")
    text = edit(text, "windows=32,initial=8,clean=0,", "windows=40,initial=8,clean=0,strikes=0,")
    text = edit(text, "{MIX_JOBS, 0}", "{MIX_JOBS, 0, 0}")
    text = edit(text, 'next_clean=%u,ok=%d', 'next_clean=%u,strikes=%u,wait=%lu,target=%lu,next_strikes=%u,ok=%d')
    return edit(text, "feedback.next.n, feedback.next.clean, feedback.ok",
                "feedback.next.n, feedback.next.clean, feedback.in.strikes,\n"
                "           (unsigned long)feedback.wait, (unsigned long)target, feedback.next.strikes, feedback.ok")

def transport(text):
    return edit(parent_transport(text),
                "measure_feedback(feedback, (m->visits[0].raw >> 16) & 63u);",
                "measure_feedback(feedback, (m->visits[0].raw >> 16) & 63u,\n"
                "                         m->visits[0].time.hi, m->visits[m->kept - 1].time.hi);")

def host():
    text = blob("host.inc")
    text = edit(text, "    const unsigned order[] = {2,2,2,2,0,0,0,2};", "")
    text = text.replace("n = 1;", "n = 6;").replace("order[pos] != 0", "1").replace("order[pos]", "2")
    start = text.index("    for (unsigned n = 6;", text.index("    for (unsigned n = 6;") + 1)
    return text[:start] + (HERE / "transitions.inc").read_text() + text[text.index("    for (unsigned b", start):]

class Input(accepted["Input"]):
    def read_text(self):
        if self.name == "host.inc":
            return host()
        text = super().read_text()
        if self.name == "window.h":
            text = edit(text, "SECOND_COUNT = 1610483, OBSERVE_COUNT = 2150000", "SECOND_COUNT = 1350000")
            text = edit(text, "arms=w00..w31,", "arms=w00..w39,")
            text = edit(text, "jobs=1..8", "jobs=6..8")
            text = edit(text, "second=1610483,observe=2150000", "second=1350000,observe=2150000/2000000/2252109/2000000x7")
        return text

def makefile():
    return parent_make().replace("q8_pi_sd_feedback", "q8_pi_sd_priced").replace(
        "q8feedback27", "q8priced27").replace("T64 Q8 SD Feedback", "T64 Q8 SD Priced")

accepted.update(run=run, makefile=makefile)
accepted["Input"] = Input
base["transport"] = transport

if __name__ == "__main__":
    main = main.replace(') q8_pi_sd_feedback.z64', ') q8_pi_sd_priced.z64').replace("q8feedback27", "q8priced27")
    exec(compile("if True:" + main, BASE + "stream.py", "exec"), accepted)
