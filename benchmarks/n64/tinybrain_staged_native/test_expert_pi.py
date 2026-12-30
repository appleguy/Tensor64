"""Run resident expert split PI against the ordinary register model."""
import os
from pathlib import Path
import subprocess
import unittest

from joint_description_v8 import bind
from multi_resident_test import register_mock

HERE = Path(__file__).resolve().parent


def fixture():
    # Both down shapes, adjacent paired gate/up, synthetic guarded slots.
    layers = []
    for down in (53, 37):
        sectors = dict(gate=56, up=56, down=down)
        roles = {role: dict(first_lba=16195000+20000*i, bands=12 if i==2 else 8,
                            rows=64, valid_bytes=n*512-256, padded_bytes=n*512)
                 for i,(role,n) in enumerate(sectors.items())}
        packets = []
        offset = 0
        for j in range(28):
            role = ("gate","up")[j%2] if j<16 else "down"
            index = j//2 if j<16 else j-16
            packets.append(dict(index=index,row=index*64,role=role,offset=offset))
            offset += sectors[role]*512
        layers.append(dict(roles=roles,packets=packets))
    return dict(layers=2,experts=24,sector_bytes=512,image_lba=16160000,expert_layers=layers)


HEADER = r"""
#include "v8_image_c_ahead.h"
#include "resident.inc"
#define RQ_DEPLOYED_LBAS 0
#include "resident_attention.inc"
enum { MR_COUNT=2, MR_MAX_QUOTA=1, MRP_LAYERS=2 };
static const unsigned mr_base[]={0x10100800u,0x10200800u};
static const unsigned mr_size[]={784384,686080};
static const unsigned mr_start[]={0,1,2}, mrp_guards[][2]={{4,4},{4,4}};
#include "joint_placement_reader.inc"
"""

TEST = r"""
#define V8C_EXPERT_PI 1
#define V8C_ATTENTION_PI 1
#include "v8_image_c_head_pi.h"
static bool joined=true;
static bool v8c_xp_landing(void *ram) {
    return joined && (ram==decoder || ram==landing);
}
static void begin(unsigned l) {
    reset_mock(NORMAL);
    rx_hits=0;
    assert(!v8_image_c_begin(&controller));
    rh.phase=2;
    mr_session(&controller,false);
    mr_wave=(__typeof__(mr_wave)){.layer=l,.limit=28,.count=1,.slot=l,.active=true};
    mr_wave.batch[0]=mr_ready[l]=mr_wave.prior[0]=mr_wave.next_id[0]=2;
    joined=true;
    owner=5;
    expect_direct=true;
}
static void success(unsigned layer,bool early) {
    begin(layer);
    for (unsigned j=0;j<28;++j) {
        struct mrd_transfer p;
        assert(mrd_lookup(layer,2,j,&p));
        unsigned file_offset=(p.lba-16160000u)*512u;
        assert(mrd_matches_image_offset(&p,file_offset));
        assert(!mrd_matches_image_offset(&p,file_offset+1u));
        assert(!mrd_matches_image_offset(&p,(p.lba-V8C_PACKED_FIRST)*512u));
        owner=j<16?5:7;
        expected_lba=p.lba;
        unsigned src=mr_base[layer]+p.offset;
        staged_lba[index_of(src)]=p.lba;
        void *dst=j&1?landing:decoder;
        expect_direct=dst==decoder;
        assert(!v8c_xp_start(&controller,p.lba,p.sectors,dst));
        assert(v8c_hp_pending() && v8c_hp.source==src && tuple==V8C_PWD0);
        assert(mr_wave.next==j && mr_wave.joined[0]==(1u<<j)-1);
        if (early && j && j!=16) {
            /* Only the prior landing may be consumed here. */
            joined=false;
            ticks+=200;
            joined=true;
        }
        assert(!v8c_xp_join(&controller,p.lba,p.sectors,dst));
        assert(v8c_hp.span>=v8c_hp.wait && !v8c_hp_pending() && tuple==V8C_BOOT);
        assert(mr_wave.next==j+1 && controller.calls==j+1 && controller.restored==j+1);
    }
    assert(mr_wave.joined[0]==MR_COMPLETE && controller.stages==0 && rx_hits==28);
    assert(!v8_image_c_finish(&controller) && controller.quiesced);
}
static void reject(unsigned cause) {
    begin(0);
    struct mrd_transfer p;
    assert(mrd_lookup(0,2,0,&p));
    expected_lba=p.lba;
    staged_lba[index_of(mr_base[0])]=p.lba;
    if (cause==0) mr_ready[0]=MR_EMPTY;
    if (cause==1) mr_wave.prior[0]=1;
    if (cause==2) mr_wave.next_id[0]=1;
    if (cause==3) owner=7;
    if (cause==4) mr_wave.joined[0]=1;
    if (cause==5) ++p.lba;
    if (cause==6) ++p.sectors;
    if (cause==7) joined=false;
    if (cause==8) mr_wave.slot_by_expert[2]=MR_EMPTY;
    void *ram=cause==9 ? decoder+64 : decoder;
    assert(v8c_xp_start(&controller,p.lba,p.sectors,ram)<0);
    assert(!v8c_hp_pending() && !controller.armed && !mr_wave.next && !consumed);
}
static void retain(unsigned cause) {
    begin(0);
    struct mrd_transfer p;
    assert(mrd_lookup(0,2,0,&p));
    expected_lba=p.lba;
    staged_lba[index_of(mr_base[0])]=p.lba;
    int reason=setjmp(retained);
    if (!reason) {
        assert(!v8c_xp_start(&controller,p.lba,p.sectors,decoder));
        if (cause==0) mr_wave.next++;
        if (cause==1) mr_ready[0]=MR_EMPTY;
        if (cause==2) owner=7;
        if (cause==3) rh.phase++;
        if (cause==4) v8c_xp_start(&controller,p.lba,p.sectors,landing);
        if (cause==5) fault=NO_RESTORE;
        if (cause==6) joined=false;
        v8c_xp_join(&controller,p.lba,p.sectors,cause==7?landing:decoder);
        assert(false);
    }
    assert(reason==(cause==4?220:cause==5?229:227));
    assert(v8c_hp_pending() && !controller.calls && !mr_wave.joined[0] && lock);
    /* End this isolated host fault scenario. No device recovery is implied. */
    memset(&v8c_hp,0,sizeof v8c_hp);
}
int main(void) {
    for (unsigned l=0;l<2;l++) {
        success(l,false);
        success(l,true);
    }
    assert(rx_count[2].hits==112 && rx_count[2].hit_bytes==2*(784384+686080));
    for (unsigned f=0;f<10;f++) reject(f);
    for (unsigned f=0;f<8;f++) retain(f);
}
"""


class ExpertPI(unittest.TestCase):
    def test_split(self):
        runtime = bind((HERE/"multi_resident_runtime.inc").read_text(), fixture())
        # The resident guest counts SD stages plus already resident hits.
        core = (HERE.parent/"tinybrain/v8_image_c.h").read_text()
        marker = "static inline int v8_image_c_begin("
        core = core.replace(marker, HEADER + runtime + marker).replace(
            "c->calls!=c->stages", "c->calls!=c->stages+rh.hits+rq.hits+rx_hits")
        test = register_mock(core) + "\n#undef ctx\n" + TEST
        out = Path(os.environ.get("T64_TEST_DIR", HERE))
        model = out/f"expert-pi-model-{os.getpid()}"
        self.addCleanup(model.unlink, missing_ok=True)
        subprocess.run(["cc","-std=gnu11","-Wall","-Wextra","-Werror",
                        "-Wno-unused-variable","-Wno-unused-function",
                        "-I",str(HERE),"-I",str(HERE.parent/"tinybrain"),
                        "-x","c","-","-o",str(model)],input=test,text=True,
                       check=True, env=dict(os.environ,TMPDIR=str(out)))
        subprocess.run([str(model)],check=True)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
