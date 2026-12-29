"""Offline-only historical control vs boot, both pipelined and serial."""
from pathlib import Path
from run import replace


def instrument(guest, *, rate=False):
    here = Path(__file__).resolve().parent
    profile = (here.parent/"common/t64_pi_profile.h").read_text()
    window = (here/"control.inc").read_text()
    if rate:
        guest = replace(guest, "0x10081000u+i*CAP", "0x10081000u+i*65536u")
        window = replace(window, "    w->data=control_arm(k)?t64_pi_set(T64_PI_WINDOW):t64_pi_read();",
                         """    const unsigned target=control_arm(k)?T64_PI_WINDOW:0x010f0505u;
    w->data=t64_pi_set(target);""")
        window = replace(window, "w->data==(control_arm(k)?T64_PI_WINDOW:boot_tuple)", "w->data==target")
        window = replace(window, "control_arm(k)?t64_pi_set(boot_tuple):t64_pi_read()", "t64_pi_set(boot_tuple)")
    control = f"#define T64_PI_PWD {4 if rate else 5}\n"+profile+"\n"+window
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
    guest = guest.replace("TBCI,", "TBCT,").replace("tbci28", "tbct28")
    if rate:
        return guest.replace("TBCT,", "TBR4,").replace("tbct28", "tbr428").replace("Packed control", "Packed rate")
    return guest
