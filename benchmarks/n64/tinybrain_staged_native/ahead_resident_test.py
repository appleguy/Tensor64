"""Replay matched b18 demands through the emitted ordinary readers on a host."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import build
from ahead_resident_build import configuration, variant
from mixed_build import deployed_lookup
from multi_resident_test import feed, register_mock
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent


def mock_source(source):
    controller = source[source.index("#ifndef T64_V8_IMAGE_C_H"):source.index(
        "#ifdef TB_PACKED_EXECUTOR", source.index("static inline int v8_image_c_finish("))]
    text = register_mock(controller)
    text = edit(text, "static uint32_t expected_lba, sd_bytes, pi_bytes;", """static uint32_t expected_lba, sd_bytes, pi_bytes;
static uint32_t sd_ready_at, issued_addr, issued_sector, issued_count;
static unsigned selects, sd_commands, busy_on_project, last_command;
static bool landing_live, inject_owner_fault;
static uint32_t pair_lba, pair_current, pair_post, pair_ready, pair_project, pair_fold;
static unsigned pair_next;""")
    start = text.index("    case V8C_CMD:")
    end = text.index("    case V8C_ARG1:", start)
    text = text[:start] + """    case V8C_CMD:
        if (sd_ready_at && ticks<sd_ready_at) return 0x80000000u|last_command;
        if (sd_ready_at) {
            staged=issued_count;
            staged_lba[index_of(issued_addr)]=issued_sector;
            sd_ready_at=0;
        }
        return (status_error ? 0x40000000u : 0) | last_command;
""" + text[end:]
    text = edit(text, "        switch(v) {", "        last_command=v;\n        switch(v) {")
    text = edit(text, "case 'I': assert(lock && !staged); sector=arg0; break;",
                "case 'I': assert(lock && !staged && !sd_ready_at && !landing_live); "
                "++selects; sector=arg0; break;")
    text = edit(text, "assert(lock && sector==expected_lba && v8c_admitted(sector,arg1));\n"
                "            staged_lba[index_of(arg0)]=sector;",
                """assert(lock && !sd_ready_at && !staged && !landing_live && v8c_admitted(sector,arg1));
            ++sd_commands;
            issued_addr=arg0;
            issued_sector=sector;
            issued_count=arg1;
            sd_ready_at=ticks+95u;
            if (!pair_lba && rh.phase==2 && mr_wave.layer==10 && v8c_ahead_pending()) {
                pair_lba=sector;
                pair_current=expected_lba;
                pair_next=mr_wave.next%28;
                pair_post=ticks;
                pair_ready=sd_ready_at;
            }
            printf("SD,%u,%08x,%u\\n",(unsigned)sector,(unsigned)arg0,(unsigned)arg1);""")
    text = edit(text, "            else staged=arg1;", "")
    text = edit(text, "    assert(staged_lba[idx]==expected_lba);", """    assert(!sd_ready_at && !landing_live && staged_lba[idx]==expected_lba);
    printf("PI,%u,%08x,%u\\n",(unsigned)expected_lba,src,n);
    if (pair_lba==expected_lba && rh.phase==2 && mr_wave.layer==10) {
        assert(pair_post<pair_project && pair_project<pair_fold && pair_fold<=ticks &&
               pair_ready<=ticks && src==V8C_CART && n==28672);
        printf("PAIR,phase=2,layer=10,next=%u,current_lba=%u,next_lba=%u,cart=%08x,bytes=%u,"
               "post=%u,project=%u,fold_release=%u,sd_model_ready=%u,pi=%u\\n",
               pair_next,(unsigned)pair_current,(unsigned)pair_lba,src,n,(unsigned)pair_post,
               (unsigned)pair_project,(unsigned)pair_fold,(unsigned)pair_ready,ticks);
    }""")
    return text


def host_callbacks():
    host = (build.HERE / "multi_resident_host.inc").read_text()
    host = edit(host, "assert(i<batch->count && payload==decoder && staged==0 && !clean && tuple==V8C_BOOT);",
                """assert(i<batch->count && payload==decoder && aa_landing==op && !clean && tuple==V8C_BOOT);
    assert(i ? landing_live : !landing_live);
    landing_live=true;
    busy_on_project+=sd_ready_at>ticks;
    if (pair_lba && !pair_project) pair_project=ticks;
    mock_sp=SP_STATUS_DMA_BUSY;
    ticks+=37;
    mock_sp=SP_STATUS_HALTED;
    if (inject_owner_fault && aa_next_op) return false;""")
    host = edit(host, "{ (void)ctx; (void)op; ++released; return true; }",
                "{ (void)ctx; (void)op; assert(landing_live); landing_live=false; if (pair_project && !pair_fold) pair_fold=ticks; ++released; return true; }")
    host = edit(host, "    for (unsigned phase=1;phase<=4;phase++) {",
                "    for (unsigned phase=1;phase<=4;phase++) {\n"
                "        unsigned started=ticks, sdwait=controller.sd_ticks, busy=busy_on_project;")
    host = edit(host, "               pi_bytes-pb,x->fills,x->fill_bytes,x->hits,x->hit_bytes);",
                """               pi_bytes-pb,x->fills,x->fill_bytes,x->hits,x->hit_bytes);
        assert(!landing_live && !v8c_ahead_pending() && !sd_ready_at);
        assert(aa_counts[phase].submitted==aa_counts[phase].claimed);
        assert(aa_counts[phase].released==16u*(x->fills+x->bypass+x->hits)/28u);
        printf("MODEL,%u,%u,%u,%u\\n",phase,(unsigned)(ticks-started),
               (unsigned)(controller.sd_ticks-sdwait),busy_on_project-busy);""")
    host = edit(host, "    mr_report(4);", """    assert(selects==sd_commands && selects==posted);
    mr_report(4);
    aa_report(4);""")
    start = host.index("    reset_mock(NORMAL);", host.index("    aa_report(4);"))
    stop = host.index("\n#endif\n}", start)
    host = host[:start] + """    if (aa_mode==1) {
        reset_mock(NORMAL);
        assert(!v8_image_c_begin(&controller));
        mr_layers=0;
        rh.phase=1;
        inject_owner_fault=true;
        if (!setjmp(retained)) {
            wave(1,0);
            assert(false);
        }
        assert(lock && !controller.quiesced && mr_wave.active && aa_next_op &&
               landing_live && v8c_ahead_pending() && sd_ready_at);
        puts("AHEAD retained unfinished SD and RDRAM ownership after a failed consumer");
    }""" + host[stop:]
    return host


def run(source, lookup, inputs):
    wrapper = source[source.index("static inline void mr_choose("):
                     source.index("#ifndef TB_PACKED_KERNELS_H",
                                  source.index("extern enum v8x_result __real_v8x_execute("))]
    test = "#define MULTI\n" + mock_source(source)
    test += '\n#undef ctx\n#include "v8_live_bind.h"\n' + lookup + inputs
    test += """
static uint32_t mock_sp=1;
#define SP_STATUS (&mock_sp)
#define SP_STATUS_HALTED 1u
#define SP_STATUS_DMA_BUSY 2u
#define SP_STATUS_DMA_FULL 4u
#define debugf printf
static struct {unsigned calls,batches;} current;
""" + wrapper + host_callbacks()
    with tempfile.TemporaryDirectory(prefix="ahead-resident-", dir="/Volumes/sNVM/agent-work") as folder:
        exe = str(Path(folder) / "reader")
        subprocess.run(["cc", "-O2", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
                        "-Wno-unused-function", "-Wno-unused-variable",
                        "-Dv8x_execute=__real_v8x_execute", "-I", str(build.CORE),
                        str(build.CORE / "v8_executor.c"), str(build.CORE / "v8_live_bind.c"),
                        "-x", "c", "-", "-o", exe], input=test, text=True, check=True)
        return subprocess.check_output([exe], text=True)


def rows(log, kind):
    return [line for line in log.splitlines() if line.startswith(kind + ",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", type=Path)
    parser.add_argument("score", type=Path)
    for name in ("policy", "template", "transport", "producer-evidence"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.mode = "active"
    cfg = configuration(args)
    phases, inputs = feed(args.routes, args.score)
    lookup = deployed_lookup()
    native = build.HERE / "native.c"
    source = build.source(native)
    active = run(variant(native, source, **cfg), lookup, inputs)
    cfg["mode"] = "serial"
    serial = run(variant(native, source, **cfg), lookup, inputs)
    # The failed-consumer test appends transfers after the successful capture.
    active, fault = active.split("TBAH,AHEAD,i=4", 1)
    done, fault = fault.split("\n", 1)
    active += "TBAH,AHEAD,i=4" + done + "\n"
    assert "AHEAD retained unfinished SD and RDRAM ownership" in fault
    for event in ("SD", "PI", "IO"):
        assert rows(active, event) == rows(serial, event)
    assert [r[5:] for r in rows(active, "TBAH") if ",WAVE," in r] == [
        r[5:] for r in rows(serial, "TBAS") if ",WAVE," in r]
    saves = 0
    hits = (0, 168, 84, 504)
    for a, s, io, expected_hits, physical in zip(rows(active, "MODEL"), rows(serial, "MODEL"),
                                                  rows(active, "IO"), hits, phases, strict=True):
        i, elapsed, wait, busy = map(int, a.split(",")[1:])
        _, control, baseline_wait, idle = map(int, s.split(",")[1:])
        fill, fb, reuse, rb = map(int, io.split(",")[-4:])
        assert not idle and busy and reuse==expected_hits
        assert baseline_wait>wait and control>elapsed
        saved = physical["resident_expert"]["hit_bytes"]
        calls = physical["sd_calls"] + physical["resident_expert"]["hits"] - reuse
        size = physical["sd_bytes"] + saved - rb
        print(f"phase {i}: fixed SD {calls} stages / {size} B; active/serial modeled "
              f"ticks {elapsed}/{control}, SD wait {wait}/{baseline_wait}, "
              f"project callbacks seeing modeled SD busy={busy}, fill={fill}/{fb}")
        saves += control-elapsed
    for log, tag in ((active, "TBAH"), (serial, "TBAS")):
        print("\n".join(row for row in rows(log, tag) if ",AHEAD," in row))
    pairs = rows(active, "PAIR")
    assert len(pairs) == 1
    print(pairs[0])
    print(f"Identical SD command keys and PWD0 PI addresses; modeled saved ticks={saves}.")
    print(fault.splitlines()[-1])


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
