"""Exercise same-layout fixed, serial, early and repriced replacement C readers."""

import argparse
from pathlib import Path

import ahead_resident_test as ahead
import joint_carry_test as carry_test
import joint_carry_v8 as carry
import joint_fill_v8 as fill
import joint_guest_build as guest
from joint_guest_test import emitted_sd
from joint_placement_test import b10, check, lines
from resident_frequency_build import edit


def fixture(source, *, fill_on=False, phases=4, fault=None):
    source = carry_test.instrument(source, fault=fault=="pi")
    # The production GATE owner spans the full batch. The ordinary mock
    # originally cleared it after each read; match production for SD_READY.
    source = edit(source, "    owner=0;\n    *payload=decoder;", "    *payload=decoder;")
    source = edit(source, "static uint32_t v8c_read(uint32_t a) {",
                  "static uint32_t v8c_read(uint32_t a) {\n    assert(!sd_ready_at || a==V8C_CMD);")
    if not fill_on:
        return source
    marker=f"    jv_report({phases});"
    source=edit(source,marker,marker+f"\n    jf_report({phases});")
    if fault not in ("sd","key"):
        return source
    source=edit(source,"static bool landing_live, inject_owner_fault;",
                "static bool landing_live, inject_owner_fault, inject_slot_fault;")
    if fault=="sd":
        marker="        return (status_error ? 0x40000000u : 0) | last_command;"
        source=edit(source,marker,"""        if (inject_slot_fault && v8c_ahead_pending() && v8c_ahead.key)
            return 0x40000000u | last_command;
"""+marker)
    else:
        marker="        v8c_ahead_expect_slot(&controller,lba,sectors,source);"
        source=edit(source,marker,"""        if (inject_slot_fault) v8c_ahead.source^=512u;
"""+marker)
    marker='    puts("SD_SUCCESS");'
    return edit(source,marker,marker+"""
    reset_mock(NORMAL);
    assert(!v8_image_c_begin(&controller));
    inject_slot_fault=true;
    if (!setjmp(retained)) {
        for (unsigned phase=1;phase<=sizeof trace_count/sizeof trace_count[0];phase++) {
            rh.phase=phase;
            mr_layers=0;
            for (unsigned layer=0;layer<12;layer++) wave(phase,layer);
        }
        assert(false);
    }
    assert(lock && !controller.quiesced && mr_wave.active && jv.fill && v8c_ahead_pending());
    unsigned expert=mr_wave.batch[mr_wave.next/28], local=mr_wave.slot_by_expert[expert];
    assert(local<mr_wave.count && mr_ready[mr_wave.slot+local]==MR_EMPTY);
    assert(mr_wave.joined[local]==1u && !v8c_ahead.ready);
    puts("replacement async fault retained ticket and slot; no next PI or new identity");
    return 0;""")


def fill_rows(log, early, phases, io):
    rows = lines(log, "HOST,FILL,")
    assert len(rows)==phases
    total=0
    for i,(row,counts) in enumerate(zip(rows,io,strict=True),1):
        metrics={k:int(v) for k,v in (part.split("=") for part in row.split(",")[2:])}
        groups=counts[5]//28 if i>1 else 0
        posts=26*groups if early else 0
        assert (metrics["i"],metrics["groups"],metrics["submit"],metrics["ready"],
                metrics["claim"])==(i,groups,posts,posts,posts)
        total+=posts
        print("FILL", i, groups, posts)
    return total


def main():
    p=argparse.ArgumentParser(description=__doc__)
    guest.options(p)
    for name in ("serial","early","repriced","b18-routes","b18-score","b10-routes","b10-score"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    cfg=guest.configuration(a)
    assert a.carry_policy and a.carry_actions and a.placement
    source_path=guest.build.HERE/"native.c"
    source=guest.build.source(source_path)
    for name,feed,phases in (("b18",ahead.feed(a.b18_routes,a.b18_score)[1],4),
                             ("b10",*b10(a.b10_routes,a.b10_score))):
        native=guest.variant(source_path,source,**dict(cfg,replay_phases=phases))
        def run(emitted, is_fill=False, fault=None):
            return emitted_sd(emitted,feed,phases,fault=bool(fault),
                              instrument=lambda c:fixture(c,fill_on=is_fill,phases=phases,fault=fault))
        fixed=run(native).split("SD_SUCCESS",1)[0]
        io,_=check(fixed,cfg["placement"],phases)
        carry_test.summarize(name,"fixed",fixed,0,io)
        primary=carry.apply(native,carry.load(a.carry_policy,a.carry_actions))
        previous=run(primary).split("SD_SUCCESS",1)[0]
        matched={}
        for label, schedule, selector in (("serial",a.serial,a.carry_policy),
                                          ("early",a.early,a.carry_policy),
                                          ("repriced",a.early,a.repriced)):
            selected=carry.apply(native,carry.load(selector,a.carry_actions))
            mode="serial" if label=="serial" else "early"
            emitted=fill.apply(selected,fill.load(schedule),mode)
            log=run(emitted,True).split("SD_SUCCESS",1)[0]
            normalized=log.replace("TBJE,","TBJC,").replace("TBJF,","TBJC,")
            assert carry_test.identities(fixed)==carry_test.identities(log)
            replacements,io=carry_test.check_carry(normalized,False,cfg["placement"],phases,fixed)
            posts=fill_rows(log,mode=="early",phases,io)
            print(name,label,"issued slot posts",posts)
            carry_test.summarize(name,label,normalized,replacements,io)
            matched[label]=normalized
            if label=="early" and name=="b18":
                for fault in ("sd","key","pi"):
                    faulty=run(emitted,True,fault)
                    assert ("replacement final PI fault retained custody" if fault=="pi"
                            else "replacement async fault retained ticket and slot") in faulty
                    print(name,label,fault,"fault custody passed")
        for key in ("SD,","PI,","IO,","TBJC,WAVE,","LEASE,", "HOST,JOINT,"):
            expected=lines(previous,key)
            assert expected==lines(matched["serial"],key)==lines(matched["early"],key), key
        print(name,"matched full SD/PI addresses, requests, bytes, masks, joins and carry")


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
