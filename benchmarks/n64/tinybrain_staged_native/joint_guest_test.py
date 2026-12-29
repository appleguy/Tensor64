"""Run identical C dispatch with alternate grants and actual emitted V8 hooks."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import ahead_resident_test as ahead
import head_pi_resident_test as hp
import down_resident_test as down_test
import down_resident_build as down_build
from joint_guest_build import build, configuration, options, variant
from resident_frequency_build import edit

MARK = "#ifndef T64_JOINT_GUEST_CONSUMER_H"


def compile_run(test, *, v8=False):
    with tempfile.TemporaryDirectory(prefix="joint-guest-", dir="/Volumes/sNVM/agent-work") as folder:
        exe = str(Path(folder) / "reader")
        flags = ["-Dv8x_execute=__real_v8x_execute", str(build.CORE/"v8_executor.c"),
                 str(build.CORE/"v8_live_bind.c")] if v8 else []
        subprocess.run(["cc", "-O2", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
                        "-Wno-unused-function", "-Wno-unused-variable", "-I", str(build.CORE),
                        "-I", str(build.N64/"tinybrain_packed_kernels"), *flags,
                        "-x", "c", "-", "-o", exe], input=test, text=True, check=True)
        return subprocess.check_output([exe], text=True)


def emitted_head(native,tinybrain):
    base = hp.extract(native, "#ifndef T64_V8_IMAGE_C_H", "static inline bool v8c_mapping(")
    resident = hp.extract(native, "/* Exact contiguous packed head range", "#ifndef T64_V8_IMAGE_C_HEAD_PI_H")
    resident = resident[:resident.index("\n}", resident.index("static void rh_publish("))+2]
    ctrl = hp.extract(native, "#ifndef T64_V8_IMAGE_C_HEAD_PI_H", "void hp_abort(void)")
    ready = hp.extract(native, "static _Alignas(64) uint8_t hp_second[65536];", "static int bind_packets(")
    adapter = hp.extract(native, MARK, "static void report_ops(")
    head = hp.extract(hp.donor("head.c"), "_Static_assert(307*104",
                      "#ifdef TB_PK_HEAD_AUDIT\nbool tb_pk_head_test_scores")
    output = hp.extract(tinybrain, "static int output_head(", "extern const void *jv_down(")
    fixture = (hp.FIXTURE.replace("hp_ram(i)", "jv_ram(JV_HEAD_RAM==2 ? i%2 : 0)")
               .replace("hp_scan.consuming", "jv.pull")
               .replace("hp_mode==1", "JV_HEAD_RAM==2"))
    fixture = edit(fixture, '    ++consumed;\n    if (fault_consumer)',
                   '    printf("USE,%u\\n",i);\n    ++consumed;\n    if (fault_consumer)')
    main = (hp.MAIN.replace("!hp_scan.active && !hp_scan.consuming", "!jv.kind && !jv.pull")
            .replace("hp_mode==1", "JV_HEAD_RAM==2").replace("hp_scan.consuming", "jv.pull")
            .replace("controller.failure==231", "controller.failure==232"))
    main = main[:main.index("    assert(!hp_counts")] + main[main.index('    puts("SUCCESS");'):]
    main = edit(main, '    puts("SUCCESS");', '    jv_report(4);\n    puts("SUCCESS");')
    stubs = """
#include "v8_live_bind.h"
enum { MR_EMPTY=24 };
static struct { unsigned layer,count; uint8_t slot_by_expert[24]; bool active; } mr_wave;
static struct { unsigned lba[3],down; } mr_map[12];
static const struct v8x_callbacks *aa_original;
static struct { bool ready; } v8c_ahead;
static int v8c_ahead_submit(struct v8_image_c *c,unsigned lba,unsigned n)
{ (void)c; (void)lba; (void)n; assert(false); return -1; }
static void v8c_ahead_expect(struct v8_image_c *c,unsigned lba,unsigned n)
{ (void)c; (void)lba; (void)n; assert(false); }
static bool v8c_ahead_poll(struct v8_image_c *c) { (void)c; assert(false); return false; }
"""
    return compile_run(hp.REGISTERS+base+"\n#endif\n"+resident+"\n"+ctrl+hp.GUEST_STUBS+
                       stubs+ready+adapter+fixture+head+output+main)


def emitted_sd(native, feed, phases=4, *, fault=True, instrument=None):
    mock = ahead.mock_source(native)
    # Keep the actual delayed command/status mock. The comparison below
    # records complete request keys instead of the earlier AHEAD pair probe.
    mock = edit(mock, "if (!pair_lba && rh.phase==2 && mr_wave.layer==10 && v8c_ahead_pending())",
                "if (false)")
    wrapper = hp.extract(native, "static inline void mr_choose(", "#ifndef TB_PACKED_KERNELS_H")
    runtime = hp.extract(native, MARK, "static void report_ops(")
    ready = hp.extract(native, "static _Alignas(64) uint8_t hp_second[65536];", "static int bind_packets(")
    body = (build.HERE/"multi_resident_host.inc").read_text()
    i=body.index("static bool down(")
    end=body.index("static void wave(", i)
    body = body[:i]+"""
static const void *fetch(unsigned layer,unsigned expert,unsigned row,unsigned cols,unsigned format)
{
    (void)cols; (void)format;
    struct v8_band b;
    assert(!v8_lookup(layer,V8_DOWN,expert,row,&b));
    expected_lba=V8C_PACKED_FIRST+b.sector;
    return v8_image_c_read_sectors(&controller,expected_lba,b.padded_bytes/512,decoder) ? NULL : decoder;
}
static bool down(void *ctx,const struct v8x_batch *batch)
{
    owner=7;
    trace_gate=false;
    for (unsigned row=0;row<12;row++) {
        const void *p=jv_down(*(unsigned *)ctx,batch->expert,row*64,512,1,fetch);
        assert(p==decoder && decoder[127]==pattern((expected_lba-V8C_FIRST)*512+127));
        ticks+=37;
        if (inject_owner_fault && jv.kind==JV_DOWN) return false;
        jv_down_release();
    }
    owner=0;
    ++downs;
    return true;
}
"""+body[end:]
    body = edit(body, "    ++projected;", "    ++projected;\n    ticks+=37;")
    i=body.index("    reset_mock(NORMAL);", body.index("    mr_report(4);"))
    body=body[:i]+"""    jv_report(4);
    puts("SD_SUCCESS");
    reset_mock(NORMAL);
    assert(!v8_image_c_begin(&controller));
    mr_layers=0;
    rh.phase=1;
    inject_owner_fault=true;
    if (!setjmp(retained)) {
        wave(1,0);
        assert(false);
    }
    assert(lock && jv.kind==JV_DOWN && jv.pull && v8c_ahead_pending() && sd_ready_at);
    puts("joint SD fault kept pending and current consumer");
#endif
}
"""
    if phases != 4:
        body = edit(body, "phase<=4", f"phase<={phases}")
        body = edit(body, "routes[23]", "routes[V8X_TILE]")
        body = edit(body, "positions[23]", "positions[V8X_TILE]")
        body = edit(body, "mr_report(4)", f"mr_report({phases})")
        body = edit(body, "jv_report(4)", f"jv_report({phases})")
    if not fault:
        body = body[:body.index("    reset_mock(NORMAL);", body.index("SD_SUCCESS"))] + "#endif\n}\n"
    # Current operation remains physically joined while a next SD ticket can
    # read into cart. Gate SD uses original read callback; down uses the real
    # generated native reader with the bound per-band lookup fixture.
    extras = """
static uint32_t mock_sp=1;
#define SP_STATUS (&mock_sp)
#define SP_STATUS_HALTED 1u
#define SP_STATUS_DMA_BUSY 2u
#define SP_STATUS_DMA_FULL 4u
#define TAG "HOST"
#define debugf printf
static bool wrong_landing;
static unsigned ready_count, phase_index;
static struct {unsigned reads;} clocks[5][10];
static struct {unsigned calls,batches;} current;
static void tbmt_read_begin(void) {}
static void tbmt_read_end(void) { ++clocks[phase_index][owner].reads; }
static bool allowed(unsigned n) { return n>0; }
static uint32_t get_ticks(void) { return ticks; }
"""
    lookup=build.EXTRA["v8_lookup_generated.h"]
    source = ("#define MULTI\n"+mock+'\n#undef ctx\n#include "v8_live_bind.h"\n'+lookup+
                       feed+extras+wrapper+ready+runtime+body)
    return compile_run(instrument(source) if instrument else source, v8=True)


def generic_cases(abi,cases):
    dispatch=(Path(__file__).parent/"joint_guest_consumer.h").read_text()
    dispatch=dispatch.replace('#include "joint_guest.h"',abi.read_text())
    fixture=(Path(__file__).parent/"joint_guest_cases.inc").read_text()
    return compile_run("#include <assert.h>\n#include <stdio.h>\n"+dispatch+cases.read_text()+fixture)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("routes", type=Path)
    parser.add_argument("score", type=Path)
    args=parser.parse_args()
    cfg=configuration(args)
    _, feed=ahead.feed(args.routes,args.score)
    units=(build.HERE/"native.c",build.CORE/"tinybrain.c")
    original=[build.source(u) for u in units]
    logs=[]
    for grants in (1,2):
        cfg["grants"]=grants
        native,tinybrain=(variant(u,s,**cfg) for u,s in zip(units,original))
        logs.append(emitted_head(native,tinybrain))
    rows=lambda log,prefix: [r for r in log.splitlines() if r.startswith(prefix)]
    good=[log.split("SUCCESS",1)[0] for log in logs]
    identities=[[r.rsplit(",",1)[0] for r in rows(log,"PI,")] for log in good]
    assert len(identities[0])==924 and identities[0]==identities[1]
    assert rows(good[0],"PICK,")==rows(good[1],"PICK,")
    assert good[0].index("USE,0\n",good[0].index("PI,0,"))<good[0].index("PI,1,")
    assert good[1].index("PI,1,")<good[1].index("USE,0\n",good[1].index("PI,0,"))
    for i,log in enumerate(good,1):
        print("head grants",i, rows(log,"MODEL,"), rows(log,"HOST,JOINT,")[-1])
        print("first warm edge", "\n".join(log[log.index("PI,0,"):].splitlines()[:4]))
        print(logs[i-1].splitlines()[-1])
    print("identical warm transfer identities and picks",rows(good[0],"PICK,"))
    print("tail",identities[0][-1])

    sd=emitted_sd(native,feed)
    done,fault=sd.split("SD_SUCCESS",1)
    control_cfg={k:v for k,v in cfg.items() if k in {
        "layout","pinned_policy","template","transport","mode","down_policy","down_mode"}}
    control_native,control_math=(down_build.variant(u,s,**control_cfg) for u,s in zip(units,original))
    control=down_test.run(control_native,control_math,build.EXTRA["v8_lookup_generated.h"],feed,"TBDH")
    control=control.split("OUTPUT,",1)[0]
    for key in ("SD,","PI,","IO,"):
        assert rows(done,key)==rows(control,key)
    waves=lambda log:[line[5:] for line in log.splitlines() if ",WAVE," in line]
    assert waves(done)==waves(control)
    print("B18 expert SD/PI keys, bytes, prefill fills and all 48 waves match sealed down control")
    print("\n".join(rows(done,"IO,")+rows(done,"HOST,JOINT,")))
    assert "joint SD fault kept pending" in fault
    print(fault.splitlines()[-1])
    print(generic_cases(args.abi,args.cases),end="")


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
