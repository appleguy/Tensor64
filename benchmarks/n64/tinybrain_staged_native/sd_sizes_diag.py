"""Opt-in TBZD link pass only. The measured TBZS fixture stays unchanged."""
from pathlib import Path
import sys
from unittest.mock import patch
import build
import sd_probe_build as probe

OUT = "/Volumes/NVM/T64-build/tinybrain-sd-diagnostic-20261229"
SCREEN = """
/* Status is drawn once before acquisition. The single scanned-out 320x128
 * workload frame remains live until the successful handback. */
volatile uint16_t *zd_surface(void)
{
    if (!screen_ready || mode_is_park || !screen || !screen->buffer ||
        screen_w!=320 || screen_h!=128 || screen->stride!=640) return NULL;
    return (volatile uint16_t *)UncachedAddr(screen->buffer);
}
"""


def once(s, before, after):
    if s.count(before) != 1:
        raise ValueError(f"unexpected TBZS anchor {before!r}")
    return s.replace(before, after)


def instrument(s):
    def mark(anchor, action):
        nonlocal s
        s = once(s, anchor, action+"\n    "+anchor)

    s = s.replace("TBZS,", "TBZD,").replace("tbzs29","tbzd29").replace(
        "tinybrain_sd_sizes", "tinybrain_sd_diagnostic").replace("54425a53", "54425a44")
    mark("#ifndef V8C_HOST_TEST\nstatic inline uint32_t v8c_clock(void)",
         (build.HERE/"sd_sizes_strip.h").read_text())
    s = once(s,"c->quiesced=false;", "c->quiesced=false;\n    zd_fault(c,reason);")
    s = once(s,"uint32_t v=v8c_read(a);","uint32_t v=v8c_read(a);\n    if (a==V8C_LIST) zd_list=v;")
    mark("uint32_t seen=sc64aux_irq_count();",
         'if (!zd_prepare()) { debugf("TBZD,FAIL,error=291\\n"); for (;;) wait_ms(1); }')
    mark("if (v8_image_c_begin(&c))", "zd_stage=1; zd_arm=zd_job=255;")
    mark("if (v8_image_c_read_sectors(&c,V8C_FIRST+i*128,128,ram.ref+i*V8S_BYTES))",
         "{ zd_stage=2; zd_job=i; zd_lba=V8C_FIRST+i*128; zd_n=128; zd_edge=0;")
    s = once(s, "    check_pages(true);", "    }\n    zd_stage=3; check_pages(true);")
    mark("a->n=n;", "zd_stage=4; zd_arm=(unsigned)(a-arms); zd_n=n; zd_job=255;")
    mark("struct zs_job *j=&a->job[i];\n    unsigned addr=",
         "zd_stage=5; zd_job=i; zd_lba=V8C_FIRST+i*64;")
    mark("uint32_t begin=v8c_clock(), posted=a->r.posted;",
         "zd_stage=drain ? 9 : 6; zd_job=target-1; zd_lba=V8C_FIRST+zd_job*64;")
    mark("j->before=a->r.last;", "zd_stage=7; zd_edge=0;")
    mark("a->wall=v8c_clock()-a->origin;", "zd_stage=10;")
    mark("uint32_t old[4];", "zd_stage=11; zd_arm=16; zd_n=64; zd_job=255;")
    mark("uint32_t addr=V8S_RING+16*i, t=v8c_clock();",
         "zd_job=i; zd_lba=V8C_FIRST+64*i; zd_edge=0;")
    mark("int finish=v8_image_c_finish(&c);", "zd_stage=12;")
    # All edges are latched from values the original guest already reads.
    # A retained error before the first sample leaves first_pi from the prior job.
    for old,new in [
        ("c->first_pi=*PI_STATUS;", "c->first_pi=*PI_STATUS; zd_edge=1;"),
        ("*PI_STATUS=2;", "zd_edge=2; *PI_STATUS=2;"),
        ("joined=v8c_clock();", "joined=v8c_clock(); zd_edge=3;")]:
        if s.count(old)!=2:
            raise ValueError(f"unexpected PI path count {old!r}")
        s=s.replace(old,new)
    return s


def link():
    build.REF = build.CONTROLLER = probe.PIN
    driver = (build.CORE/"v8_image_c_sd_probe.h").read_text()
    build.EXTRA["v8_image_c_sd_probe.h"] = driver.replace(
        '#include "v8_image_c.h"', build.source(build.CORE/"v8_image_c.h"))
    original = build.source

    def source(unit):
        text = original(unit)
        if unit.name == "t64_status.c":
            return text+SCREEN
        if unit.name == "sd_sizes.c":
            return instrument(text)
        return text

    with patch.object(build, "source", source):
        probe.link("sd_sizes.c", "TinyBrain SD Diagnostic")


if __name__ == "__main__":
    build.NAME = probe.NAME = "tinybrain_sd_diagnostic"
    build.MAC = probe.OUT = OUT
    {"build":link, "ares":lambda:build.ares("TBZD")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
