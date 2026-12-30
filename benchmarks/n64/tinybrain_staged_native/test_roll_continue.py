"""Four rolling suffix pages interleaved with already filled expert bands."""
import unittest

import test_expert_pi as expert
import test_roll
from joint_description_v8 import bind
from test_roll_session import SESSION


def model():
    # Reuse the actual manifest lookup, slot guards and rolling register mock.
    header = expert.HEADER
    for name in ("resident.inc", "resident_attention.inc", "joint_placement_reader.inc"):
        header = header.replace(f'#include "{name}"', (expert.HERE / name).read_text())
    runtime = bind((expert.HERE / "multi_resident_runtime.inc").read_text(), expert.fixture())
    registers = SESSION[SESSION.index("static _Alignas"):SESSION.index("static void serial(")]
    registers = registers.replace("++polls==3", "++polls==12").replace(
        "if (a==hs) assert(n==65536 && head==tail);",
        """if (v8c_hp_pending()) {
            assert(a==v8c_hp.source && n==v8c_hp.sectors*512);
            if (head<tail) ++used;
        }""")
    return "#define V8C_ROLL_PLANNED 1\n" + header + runtime + CONFIG + registers + RUN


CONFIG = r"""
static uint32_t mask;
static bool hot;
static uint32_t mr_prefix_mask(unsigned slot) { assert(slot<2); return mask; }
static bool mr_resident_ready(unsigned slot,unsigned e,unsigned j) {
    return hot && mr_ready[slot]==e && (mask&(1u<<j));
}
#define V8C_ROLL_SESSION 1
#define V8C_ROLL_PREFETCH 1
#define V8C_EXPERT_PI 1
#define V8C_ATTENTION_PI 1
#define V8C_ROLL_CONTINUE 1
#include "v8_image_c_head_pi.h"
#include "v8_image_c_roll.h"
"""

RUN = r"""
void *tbmd_packet(void) { return ram[0]; }
static bool v8c_xp_landing(void *p) { return p==ram[0] || p==ram[1]; }

static void wave(unsigned layer,uint32_t bits) {
    mask=bits;
    mr_wave=(__typeof__(mr_wave)){.layer=layer,.slot=layer,.count=1,
        .active=true,.limit=2*MR_BANDS,.batch={2,3}};
    mr_wave.slot_by_expert[3]=MR_EMPTY;
    mr_wave.prior[0]=mr_wave.next_id[0]=mr_ready[layer]=2;
    unsigned first=tail, cursor=0;
    void *held=NULL;
    for (unsigned i=0;i<mr_wave.limit;++i) {
        while (cursor<mr_wave.limit && tail-v8c_roll.joined<4) {
            unsigned j=cursor++;
            if (j<MR_BANDS && (mask&(1u<<j))) continue;
            v8c_cont_submit(&c,j,tail%4);
        }
        assert(mr_wave.next==i);
        struct mrd_transfer p;
        assert(mrd_lookup(layer,mr_wave.batch[i/MR_BANDS],i%MR_BANDS,&p));
        owner=p.role==MRD_DOWN?7:5;
        void *dst=ram[i%2];
        if (i==0 && fault==1) v8c_cont_submit(&c,0,0);
        if (i==0 && fault==2) v8c_roll_boundary(&c);
        if (i==0 && fault==3) ++epoch;
        if (i==0 && fault==4) ++v8c_roll.pages[0].lba;
        if (i==0 && fault==5) ++rh.phase;
        if (i==0 && fault==6) v8c_cont_submit(&c,9,0);
        if (i==0 && fault==16) v8c_cont_submit(&c,3,1);
        if (i==0 && fault==17) mask|=2;
        if (i==0 && fault==18) v8c_roll.pages[0].key^=1u<<10;
        if (i<MR_BANDS && (mask&(1u<<i))) {
            uint32_t before=v8c_roll.joined;
            if (fault==7) {
                hot=false;
                assert(v8c_xp_start(&c,p.lba,p.sectors,dst)<0 && !c.armed);
                return;
            }
            assert(!v8c_xp_start(&c,p.lba,p.sectors,dst));
            if (fault==8) v8c_cont_ready(&c,1,0);
            if (fault==9) hot=false;
            assert(!v8c_xp_join(&c,p.lba,p.sectors,dst));
            if (!i && first==0) assert(head<tail);
            assert(v8c_roll.joined==before && !v8c_hp_pending());
        } else {
            unsigned page=v8c_roll.joined%4;
            if (fault==11) owner=7;
            if (fault==12) v8c_cont_ready(&c,i,page^1);
            v8c_cont_ready(&c,i,page);
            v8c_cont_start(&c,i,page,dst);
            if (held) {
                /* Consume and release the previous down packet before
                 * joining the next PI on the alternate landing. */
                assert(v8c_roll_pending() && held!=dst);
                v8c_cont_release(&c,i-1,held);
                held=NULL;
            }
            v8c_cont_join(&c,i,page,fault==13?ram[0]:dst);
            mr_join(3,false,p.padded);
            if (fault==14) continue;
            if (bits==0xffff && i+1<MR_BANDS) held=dst;
            else v8c_cont_release(&c,i+(fault==15),dst);
        }
    }
    assert(mr_wave.joined[0]==mask && mr_wave.next==mr_wave.limit);
    assert(tail-first==mr_wave.limit-__builtin_popcount(mask));
    v8c_roll_boundary(&c);
}
int main(void) {
    static const unsigned why[]={0,280,260,223,281,281,253,0,250,227,252,283,254,256,255,258,
                                 282,280,281};
    for (fault=0;fault<sizeof why/sizeof *why;fault++) {
        irq=pi_irq=pi_status=epoch=on=head=tail=polls=seen=starts=stops=used=0;
        tuple=V8C_BOOT; mode=0x5b00; tick=0xffffe000; hot=true;
        v8c_roll=(struct v8c_roll_state){0};
        v8c_hp.owner=NULL;
        c=(struct v8_image_c){.active=true,.acquired=true};
        int reason=setjmp(failed);
        if (reason) {
            if (reason!=why[fault]) fprintf(stderr,"fault %u expected %u got %d\n",fault,why[fault],reason);
            assert(reason==why[fault] && !stops && v8c_roll.owner==&c);
            continue;
        }
        rh.phase=2;
        mr_session(&c,false);
        v8c_roll_begin_pi(&c,ram[0],65536,ram[1],65536);
        wave(0,0x5555555);
        if (fault==7) continue;
        assert(!fault && used);
        wave(1,0xffff);
        wave(1,MR_COMPLETE);
        wave(0,0);
        v8c_roll_finish(&c);
        assert(head==tail && tail==c.stages && tail>128 && c.restored==224);
        assert(c.armed==c.calls && c.restored==c.calls && stops==1 && !on);
    }
}
"""


class TestContinuation(unittest.TestCase):
    def test_warm_and_suffix(self):
        test_roll.TestRoll.run_model(self, model())


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
