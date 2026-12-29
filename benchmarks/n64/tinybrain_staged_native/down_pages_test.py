"""Exercise the detached down path in the actual staged C callback harness."""
import argparse
from pathlib import Path

from down_pages_build import native
import joint_pages_test as base
from resident_frequency_build import edit


def observe(data,fault):
    data=base.instrument(data,failure=fault)
    # Production switches to GATE before dispatch, not inside read_band.
    data=edit(data,"    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count)",
              "    owner=5;\n    if (mr_wave.slot_by_expert[batch->expert]<mr_wave.count)")
    data=edit(data,"    owner=0;\n    *payload=decoder;", "    *payload=decoder;")
    data=edit(data,"    longjmp(retained,(int)code);",
              '    fprintf(stderr,"retain %u\\n",code); longjmp(retained,(int)code);')
    data=edit(data,"bool detached=owner==5 && v8c_pages_live();","bool detached=v8c_pages_live();")
    data=edit(data,'printf("EDGE,','if (owner==7) printf("EDGE,')
    data=edit(data,"        if (inject_owner_fault) {","        if (false) {")
    data=edit(data,"        if (inject_owner_fault && jv.kind==JV_DOWN) return false;",
              """        if (jv.kind==JV_DOWN) {
            assert(v8c_pages.state==V8P_JOINED && tuple==V8C_BOOT && !landing_live);
            assert((v8c_pages.held.key & 255)==16+row);
            assert(v8c_pages.held.sectors==down_sectors(mr_wave.layer));
            if (inject_owner_fault) {
                landing_live=true;
                mock_sp=SP_STATUS_DMA_BUSY;
                return false;
            }
        }""")
    if fault:
        data=edit(data,"jv.kind==JV_GATE && jv.pull","jv.kind==JV_DOWN && jv.pull")
        if fault=="pi":
            data=edit(data,"if (inject_pi && sd_ready_at)", "if (inject_pi && sd_ready_at && owner==7)")
    return data


def main():
    parser=argparse.ArgumentParser()
    base.guest.options(parser)
    parser.add_argument("--log-dir",type=Path,required=True)
    parser.add_argument("routes",type=Path)
    parser.add_argument("score",type=Path)
    args=parser.parse_args()
    unit,data,shape=base.native(args)
    _,feed=base.guest.ahead.feed(args.routes,args.score)
    early=base.pages.apply(unit,data,args.pages_actions.read_text(),
                           args.pages_controller.read_text(),shape,"early")
    logs=[]
    for arm in ("control","early"):
        src=native(early,arm,shape)
        log=base.guest.emitted_sd(src,feed,fault=False,instrument=lambda d:observe(d,None))
        assert "SD_SUCCESS" in log
        (args.log_dir/f"down_pages_{arm}.log").write_text(log)
        logs.append(log.splitlines())
        if arm=="early":
            for fault in ("pi","fold"):
                ret=base.guest.emitted_sd(src,feed,fault=False,instrument=lambda d:observe(d,fault))
                assert "FAULT " in ret
                print(ret.splitlines()[-1])
    waves=[[s[4:] for s in log if ",WAVE," in s] for log in logs]
    assert len(waves[0])==48 and waves[0]==waves[1]
    for prefix in ("SD,","PI,","IO,","HOST,JOINT,"):
        a,b=([r for r in log if r.startswith(prefix)] for log in logs)
        assert a and a==b,prefix
        print(prefix,len(a))
    for phase in range(1,5):
        a,b=([r.rsplit(",",1) for r in log if r.startswith(f"EDGE,{phase},")] for log in logs)
        assert a and [r[0] for r in a]==[r[0] for r in b]
        assert not sum(int(r[1]) for r in a)
        assert all(int(r[1])==(i%12!=11) for i,r in enumerate(b))
        print(phase,len(a),"down PIs",len(a)//12*11,"posts")


if __name__=="__main__":
    main()


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
