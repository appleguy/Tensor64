"""Exercise generated detached page order through the deployed expert reader."""

import argparse
from pathlib import Path
import subprocess

import joint_attention_v8 as attention
import joint_guest_build as builder
import joint_guest_test as guest
import joint_pages_v8 as pages
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent


def overlay(source, patch):
    return subprocess.check_output(["patch", "-s", "-o", "-", str(source)],
                                   input=patch.read_text(), text=True)


def native(args):
    cfg = guest.configuration(args)
    unit = guest.build.HERE/"native.c"
    data = guest.variant(unit, guest.build.source(unit), **cfg)
    consumer = guest.build.HERE/"joint_guest_consumer.h"
    if "jg_enable_detached_sd(" not in data:
        before = consumer.read_text()
        after = overlay(consumer, HERE/"joint_pages_consumer.patch")
        data = edit(data, before.replace('#include "joint_guest.h"', cfg["abi"]),
                    after.replace('#include "joint_guest.h"', cfg["abi"]))
    data = attention.apply(unit, data, args.attention_actions.read_text(), "early")
    shape = pages.load(args.pages_witness, cfg["placement"])
    alias = dict(shape, pages=[shape["pages"][0]]*2, guards=[shape["guards"][0]]*2)
    try:
        pages.validate(alias, cfg["placement"])
    except ValueError as error:
        assert "alias" in str(error)
    else:
        raise AssertionError("leased cart aliases accepted")
    return unit,data,shape


def instrument(data, *, failure=None):
    data = edit(data, "            staged=issued_count;",
                "            staged=v8c_pages_live() ? 0 : issued_count;")
    data = edit(data, "    assert(!sd_ready_at && !landing_live && staged_lba[idx]==expected_lba);",
                """    bool detached=owner==5 && v8c_pages_live();
    assert((!sd_ready_at || (detached && src!=issued_addr)) &&
           !landing_live && staged_lba[idx]==expected_lba);
    if (detached) {
        assert(v8c_pages.state==V8P_CLAIMED);
        printf("EDGE,%u,%u,%08x,%u\\n",rh.phase,expected_lba,src,sd_ready_at!=0);
        if (inject_pi && sd_ready_at) fault=PI_ERROR;
    }""")
    data = edit(data, "    case V8C_CMD:\n        if (sd_ready_at",
                "    case V8C_CMD:\n        assert(tuple==V8C_BOOT && !(pi_status&7));\n        if (sd_ready_at")
    data = edit(data, "    ++projected;", """    if (v8c_pages_live()) {
        assert(v8c_pages.state==V8P_JOINED && tuple==V8C_BOOT);
        assert(i ? landing_live : !landing_live);
        landing_live=true;
        if (inject_owner_fault) {
            mock_sp=SP_STATUS_DMA_BUSY;
            return false;
        }
    }
    ++projected;""")
    data = edit(data, "{ (void)ctx; (void)op; ++released; return true; }", """{
    (void)ctx; (void)op;
    if (v8c_pages_live()) {
        assert(landing_live && v8c_pages.state==V8P_JOINED);
        landing_live=false;
    }
    ++released;
    return true;
}""")
    data += """
bool jva_manifest(unsigned layer,unsigned index,unsigned request,unsigned *lba,unsigned *sectors)
{
    (void)layer; (void)index; (void)request; (void)lba; (void)sectors;
    assert(false);
    return false;
}
"""
    if failure=="pi":
        data = edit(data, "    if (inject_pi && mr_wave.next%28==27 && src!=V8C_CART) fault=PI_ERROR;", "")
        data = edit(data, '    puts("SD_SUCCESS");', '''    puts("SD_SUCCESS");
    reset_mock(NORMAL);
    assert(!v8_image_c_begin(&controller));
    mr_layers=0;
    rh.phase=1;
    inject_pi=true;
    int reason=setjmp(retained);
    if (!reason) {
        for (unsigned l=0;l<12;l++) wave(1,l);
        assert(false);
    }
    assert(reason==113 && lock && v8c_pages_pending() && v8c_pages.state==V8P_CLAIMED &&
           sd_ready_at && jv.kind==JV_GATE && jv.pull && jv.cursor.sd &&
           jv.rows[jv.cursor.next].opcode==JG_PI_ISSUE &&
           v8c_pages.pending.key==v8c_pages.held.key+1);
    puts("FAULT held current and pending successor through failed PI");
''')
    if failure=="fold":
        data = edit(data, "    for (unsigned phase=1;phase<=4;phase++) {",
                    """    inject_owner_fault=true;
    rh.phase=1;
    int reason=setjmp(retained);
    if (!reason) {
        for (unsigned l=0;l<12;l++) wave(1,l);
        assert(false);
    }
    assert(reason==232 && lock && v8c_pages_pending() && v8c_pages.state==V8P_JOINED &&
           jv.kind==JV_GATE && jv.pull && jv.payload==decoder && jv.cursor.sd &&
           landing_live && mock_sp==SP_STATUS_DMA_BUSY);
    puts("FAULT retained joined and pending pages after failed consumer");
    return 0;
    for (unsigned phase=1;phase<=4;phase++) {""")
    return data


def cases(args):
    consumer = guest.build.HERE/"joint_guest_consumer.h"
    dispatch = consumer.read_text()
    if "jg_enable_detached_sd(" not in dispatch:
        dispatch = overlay(consumer, HERE/"joint_pages_consumer.patch")
    dispatch = dispatch.replace('#include "joint_guest.h"', args.abi.read_text())
    fixture = (HERE/"joint_pages_cases.inc").read_text()
    return guest.compile_run("#define JG_DETACHED_SD 1\n#include <assert.h>\n#include <stdio.h>\n"+dispatch+
                             args.pages_actions.read_text()+fixture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    guest.options(parser)
    if not hasattr(builder, "page_options"):
        pages.options(parser)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("routes", type=Path)
    parser.add_argument("score", type=Path)
    args = parser.parse_args()
    unit,data,shape = native(args)
    controller = args.pages_controller.read_text()
    actions = args.pages_actions.read_text()
    _,feed = guest.ahead.feed(args.routes,args.score)
    logs = {}
    for arm in ("control","early"):
        source = pages.apply(unit,data,actions,controller,shape,arm)
        if args.timed_pages:
            from joint_clock import timed_pages
            source = timed_pages(source,arm)
        log = guest.emitted_sd(source,feed,fault=False,
            instrument=lambda data: instrument(data,failure="pi" if arm=="early" else None))
        (args.log_dir/f"joint_pages_{arm}_host.log").write_text(log)
        logs[arm] = log.partition("SD_SUCCESS")[0]
        if arm=="early":
            assert "FAULT held current and pending successor through failed PI" in log
            fold = guest.emitted_sd(source,feed,fault=False,
                                    instrument=lambda data: instrument(data,failure="fold"))
            assert "FAULT retained joined and pending pages after failed consumer" in fold
            print("PI and consumer fault cases retained both source tickets")
    rows = lambda log,prefix: [r for r in log.splitlines() if r.startswith(prefix)]
    control,early = logs.values()
    for prefix in ("SD,","PI,","IO,","HOST,JOINT,"):
        a,b = (rows(log,prefix) for log in (control,early))
        assert a and a==b, prefix
        print(prefix,len(a))
    waves = lambda log: [r.split(",",1)[1] for r in log.splitlines() if ",WAVE," in r]
    assert len(waves(control))==48 and waves(control)==waves(early)
    edges = [[s.split(",") for s in rows(log,"EDGE,")] for log in (control,early)]
    assert [e[:-1] for e in edges[0]]==[e[:-1] for e in edges[1]]
    for phase in range(1,5):
        counts = [[int(e[-1]) for e in arm if int(e[1])==phase] for arm in edges]
        n = len(counts[0])
        assert n%16==0 and sum(counts[0])==0 and sum(counts[1])==n*15//16
        print(f"phase {phase}: {n} same gate PIs, {sum(counts[1])} early successor posts")
    print("identical keys, bytes, cart reuse and ordered scored-wave callback output")
    print(cases(args),end="")


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
