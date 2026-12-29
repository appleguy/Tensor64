"""Offline-only historical control vs boot, both pipelined and serial."""
from pathlib import Path
from run import replace


def instrument(guest):
    here = Path(__file__).resolve().parent
    profile = (here.parent/"common/t64_pi_profile.h").read_text()
    control = "#define T64_PI_PWD 5\n"+profile+"\n"+(here/"control.inc").read_text()
    for old, new in [
        ("TIMED_CASES=4", "TIMED_CASES=8"),
        ("static bool piped(unsigned k) { return k==1 || k==2; }", control),
        ("        debugf(\"TBCI,RUN", "        report_window(k);\n        debugf(\"TBCI,RUN"),
        ("selective=%u", "pipe=%u"),
        ("(unsigned)piped(k)", "(unsigned)overlap_arm(k)"),
        ("const bool early=true;\n    selective=piped(k);",
         "const bool early=overlap_arm(k);\n    selective=true;"),
        ("    unsigned start=tbpt_count();\n    post(0,t,start);",
         """    if (!enter_window(k)) finish_guest(1);
    unsigned start=tbpt_count();
    windows[k].enter=start-origin;
    post(0,t,start);"""),
        ("    runs[k].end=tbpt_count()-start;", """    runs[k].end=tbpt_count()-start;
    if (!close_window(k,resets)) finish_guest(1);"""),
        ("    restore_pi();", """    /* Never send status, USB or AUX PIO at test timings. */
    if (window_open || timing_tuple()!=boot_tuple) {
        ++bad;
        if ((*PI_STATUS&7u) || t64_pi_set(boot_tuple)!=boot_tuple || (*PI_STATUS&7u)) {
            if (sc64aux_ready()) sc64aux_prepare_recovery_io();
            if ((*PI_STATUS&7u) || timing_tuple()!=boot_tuple) for (;;) {}
        }
    }
    restore_pi();"""),
        ("Packed cache", "Packed control"), ("cases=8,runs=4", "cases=8,runs=8"),
    ]:
        guest = replace(guest, old, new)
    return guest.replace("TBCI,", "TBCT,").replace("tbci28", "tbct28")
