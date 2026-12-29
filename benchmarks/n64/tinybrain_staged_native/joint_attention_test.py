"""Exercise the emitted matrix, action consumer and ordinary controller on a host."""

import argparse
from pathlib import Path

import ahead_resident_test as ahead
import head_pi_resident_test as hp
import joint_attention_v8 as attention
import joint_guest_build as guest
from joint_guest_test import MARK, compile_run
from resident_frequency_build import edit

HERE=Path(__file__).resolve().parent


def mock(native):
    data=ahead.mock_source(native)
    data=edit(data, "static uint32_t expected_lba, sd_bytes, pi_bytes;",
              """static uint32_t expected_lba, sd_bytes, pi_bytes;
static unsigned pi_ordinal, pi_done_at;
static bool second_landing(void *);
""")
    data=edit(data, "if (pi_status==1 && fault!=STUCK)", "if (pi_status==1 && fault!=STUCK && ticks>=pi_done_at)")
    data=edit(data, "(dst==landing ||", "(dst==landing || second_landing(dst) ||")
    data=edit(data, "if (!pair_lba && rh.phase==2 && mr_wave.layer==10 && v8c_ahead_pending())", "if (false)")
    data=edit(data, "    unsigned idx=index_of(src);", """    unsigned idx=index_of(src);
    unsigned band=pi_ordinal++, within=band%32;
    unsigned local=within<12 ? within : within<16 ? within-12 : within<20 ? within-16 : within-20;
    unsigned previous_values=4*(band/32)+(within<16 ? 0 : within<20 ? within-16 : 4);
    assert(band<384 && n==(within>=16 && within<20 ? 52224u : 28672u));
    assert(src==RQ_CART+band*28672u+previous_values*(52224u-28672u));
    assert(second_landing(p)==(rh.phase>1 && (local&1u)));
    assert(rh.phase==1 ? staged==n/512u : !staged);
    expected_lba=rq_lba[band];
    if (rh.phase>1) assert(v8c_hp.lba==expected_lba && rq.visited==band);
    pi_done_at=ticks+50;
    printf("DST,%u,%d\\n",band,second_landing(p));""")
    return data


def emitted(native,kernel):
    ready=hp.extract(native,"static _Alignas(64) uint8_t hp_second[65536];","static int bind_packets(")
    wrapper=hp.extract(native,"static inline void mr_choose(","#ifndef TB_PACKED_KERNELS_H")
    # Include the manifest callback and actual project_matrix through its fault exit.
    start=kernel.index("extern bool jva_open(")
    end=kernel.index("\n}",kernel.index('return fail("packed projection");',start))+2
    matrix=kernel[start:end]
    test = mock(native) + '\n#undef ctx\n#include "v8_live_bind.h"\n#include "packed_kernels.h"\n'
    test += guest.build.EXTRA["v8_lookup_generated.h"]
    test += """
#define TAG "HOST"
#define debugf printf
#define SP_STATUS (&mock_sp)
#define SP_STATUS_HALTED 1u
#define SP_STATUS_DMA_BUSY 2u
#define SP_STATUS_DMA_FULL 4u
static unsigned mock_sp=SP_STATUS_HALTED, ready_count, phase_index;
static bool wrong_landing;
static struct {unsigned reads;} clocks[5][10];
static struct {unsigned calls,batches;} current;
static unsigned get_ticks(void) { return ticks; }
static bool allowed(unsigned n) { return n>0 && n<=65536; }
static void tbmt_read_begin(void) {}
static void tbmt_read_end(void) { ++clocks[phase_index][owner].reads; }
""" + wrapper + ready + """
static bool second_landing(void *p) { return p==hp_second; }
"""
    test += hp.extract(native,MARK,"static void report_ops(")
    test += (HERE/"joint_attention_test.inc").read_text()+matrix+"\n"
    test += (HERE/"joint_attention_test_tail.inc").read_text()
    test += '\n#include "tinybrain.h"\n'+hp.extract(native,"static int decode_three(","\nstatic counter mark[6];")
    test += (HERE/"joint_attention_test_main.inc").read_text()
    return compile_run(test,v8=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    guest.options(p)
    a=p.parse_args()
    if not a.attention_actions:
        p.error("--attention-actions is required")
    cfg=guest.configuration(a)
    units=(guest.build.HERE/"native.c",guest.build.CORE/"tinybrain.c")
    native,kernel=(guest.variant(p,guest.build.source(p),**cfg) for p in units)
    records=[]
    for arm in attention.ARMS:
        out=emitted(*(attention.apply(unit,source,a.attention_actions.read_text(),arm)
                      for unit,source in zip(units,(native,kernel),strict=True)))
        lines=out.split("COMPLETE",1)[0].splitlines()
        pi=[r for r in lines if r.startswith("PI,")]
        sd=[r for r in lines if r.startswith("SD,")]
        dst=[r for r in lines if r.startswith("DST,")]
        uses=[r for r in lines if r.startswith("USE,")]
        # Limit comparison to completed runs. The injected failures below also issue PI.
        records.append((pi,sd,dst,uses))
        for i,row in enumerate((row for row in lines if row.startswith("HOST,ATPI,")),1):
            m={k:int(v) for k,v in (x.split("=") for x in row.split(",")[2:])}
            assert (m["matrices"],m["pi"],m["overlap"],m["slot0"],m["slot1"],m["bytes"])==(
                (0,0,0,0,0,0) if i==1 else (48,384,336 if arm=="early" else 0,192,192,12140544))
            assert m["pi"]==m["join"]==m["use"]==m["release"]
            print(arm,row)
        assert len(sd)==384 and len(pi)==1536 and len(dst)==1536 and len(uses)==1536
        print(arm,"\n",out.split("COMPLETE\n",1)[1],sep="")
    assert records[0]==records[1]
    print("matched cold SD, all PI source/bytes/destinations and ordered folded outputs")


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
