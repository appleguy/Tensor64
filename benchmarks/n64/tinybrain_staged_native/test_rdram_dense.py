"""Exercise generated native code with the real staged reader and a coherent host backend."""
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import build
import joint_rdram_dense as jd
import joint_strict_tickets
import joint_whole_schedule as whole
import mixed_trace_build


def plan():
    ref = json.loads(jd.REFERENCE.read_text())
    objects = []
    base = 16
    for g in sorted((g for g in ref["groups"] if g["role"] in jd.ROLES),
                    key=lambda g: (g["role"],g["layer"])):
        requests = []
        used = 0
        for part in g["requests"]:
            requests.append(dict(part, padded_bytes=part["pi_bytes"], cart_offset=used,
                                 rdram_offset=base+used))
            used += part["pi_bytes"]
        objects.append(dict(id=g["id"],layer=g["layer"],role=g["role"],offset=base,
                            payload_bytes=used,guard_lo=base-4,guard_hi=base+used,requests=requests))
        base += used+16
    return dict(alignment_bytes=16,total_bytes=base,objects=objects)


def bind(**kw):
    spec=dict(roles=list(jd.ROLES), mode="keep", native_keep=plan())
    return jd.bind(dict(spec, **kw),
                   description=json.loads((jd.REFERENCE.parent/"description_v8.json").read_text()),
                   whole=json.loads(jd.REFERENCE.read_text()), sizing="grant" not in kw,
                   nm=NM)


NM = """80010000 00010080 b scratch
80340000 000ef860 b jd_store
8042f860 B __bss_end
"""


def generate(arm):
    doc = json.loads(jd.REFERENCE.read_text())
    groups = [g for g in doc["groups"] if g["kind"] == "native"]
    _, tables = whole.native_source(groups, doc["native_capacity"], 0x12000200)
    unit = build.CORE/"v8_staged_file.c"
    with patch.object(build, "TRANSPORT", jd.TRANSPORT):
        source = jd.trace_input(unit, build.source(unit))
    source = mixed_trace_build.trace_variant(unit, source)
    source = whole.apply(unit, source, tables)
    source = joint_strict_tickets.apply(unit, source)
    return arm.apply(unit, source)


DRIVER = r"""
#include <assert.h>
static _Alignas(64) uint8_t scratch_base[65536], fallback[74240];
static unsigned calls,joins,copies,fail_at,read_calls;
static void *issued;
static uint32_t pending_lba,pending_n;
void jn_transport_grant(void *ctx,uint32_t lba,uint32_t n,void *ram) {
    assert(!issued && jd_grant(lba,n,ram,scratch_base));
    issued=ram; pending_lba=lba; pending_n=n;
}
static int stage(void *ctx,uint32_t lba,uint32_t n,void *ram) {
    assert(issued==ram && pending_lba==lba && pending_n==n && n<=128);
    if (++calls==fail_at) return -1;
    for (unsigned i=0;i<n*512;i++)
        ((uint8_t *)ram)[i]=(uint8_t)(lba+i/512+i);
    issued=NULL; ++joins;
    return 0;
}
void tbmt_read_begin(void) { ++read_calls; }
void tbmt_read_end(void) {}
void tbmt_copy_begin(void) {}
void tbmt_copy_end(void) {}
static void copied(void *ctx,size_t bytes) { copies+=bytes; }
#define TAG "mock"
#define MR_SP_JOINED 1
#define debugf(...) ((void)r)
static unsigned clocks[5][11],phase_index;
static struct {unsigned failure,armed,calls,restored;} controller;
static struct {void *owner,*planned_ram; unsigned serial_sectors,posted,joined;
    struct {unsigned key;} grant[2];} v8c_roll;
#define v8c_retain(c,n) assert(0)
static void jd_sample(void) {}
static void jd_water(void) {}
@COUNTERS@
static const uint8_t *fetch(unsigned i) {
    const struct jd_extent *e=jd_extents+i;
    unsigned n=(e->padded+65535)/65536;
    controller.calls=controller.restored=controller.armed=joins+(jd_ready[i] && jd_keep?0:n);
    const uint8_t *p=jd_fetch(e->offset,e->useful,fallback);
    if (!p) return NULL;
    assert(!issued && controller.calls==joins);
    assert(p==jd_store+e->start+224);
    for (unsigned j=0;j<e->useful;j++) {
        unsigned o=e->offset+j;
        assert(p[j]==(uint8_t)(15668224+o/512+o));
    }
    return p;
}
int main(void) {
    struct v8_staged_extent ext={0,15668224,467552},other={0,16136448,480042};
    struct v8_staged_file file={239386336,&ext,1,scratch_base,65536,128,NULL,stage,copied};
    struct v8_staged_file second=file;
    second.extents=&other; second.file_bytes=245781504;
    v8c_roll.owner=&controller;
    assert(!v8_staged_bind_pair(&file,&second));
    phase_index=1;
    for (unsigned i=0;i<37;++i) assert(fetch(i));
    assert(calls==49 && read_calls==37 && !copies);
    assert(jd_counts[1].fills==37 && jd_counts[1].chunks==49 && jd_counts[1].bytes==980480);
    assert(jd_counts[1].cold==961536 && !jd_counts[1].useful);
    for (phase_index=2;phase_index<5;++phase_index) {
        for (unsigned i=0;i<37;++i) assert(fetch(i));
        if (jd_keep) assert(jd_counts[phase_index].hits==37 && jd_counts[phase_index].useful==961536);
        else assert(jd_counts[phase_index].fills==37 && jd_counts[phase_index].cold==961536);
    }
    if (!jd_keep) {
        assert(calls==196 && read_calls==148 && !copies);
        assert(!v8_staged_unbind(true));
        return 0;
    }
    assert(calls==49 && read_calls==37 && !copies);
    /* The last norm shares the embedding's first sector. */
    assert(!v8_staged_read_at(770272,fallback,630) && copies==630 && calls==50);
    assert(!v8_staged_unbind(true));
    assert(!v8_staged_bind_pair(&file,&second));
    phase_index=1;
    /* Router 0 and FFN norm 0 also share a sector, but have distinct views. */
    assert(fetch(25) && !jd_ready[12] && calls==52);
    phase_index=2;
    assert(fetch(25) && calls==52 && fetch(12) && calls==53);
    assert(!v8_staged_unbind(true));
    assert(!v8_staged_bind_pair(&file,&second));
    fail_at=calls+2;
    assert(!fetch(25) && !jd_ready[25] && issued && failed);
    assert(!fetch(25) && v8_staged_read_packed_at(0,fallback,512));
    assert(v8_staged_unbind(false) && bound && issued && jd_active);
    issued=NULL;
    assert(!v8_staged_unbind(true) && !jd_active);
    assert(!v8_staged_bind_pair(&file,&second));
    assert(fetch(0));
    jd_store[jd_extents[0].start-1]^=1;
    assert(!fetch(0) && failed);
    assert(v8_staged_unbind(true) && bound);
}
"""


class DenseTest(unittest.TestCase):
    def test_reader(self):
        for mode in ("view","keep"):
            with self.subTest(mode=mode):
                self.run_arm(mode)

    def run_arm(self,mode):
        root = Path(os.environ.get("T64_TEST_DIR",build.HERE))
        exe = root/f"dense-test-{os.getpid()}"
        self.addCleanup(exe.unlink,missing_ok=True)
        code = generate(bind(mode=mode)) + DRIVER.replace("@COUNTERS@",jd._COUNTERS)
        subprocess.run(["cc","-std=c11","-Werror","-x","c","-","-o",str(exe)],
                       input=code,text=True,check=True,env=dict(os.environ,TMPDIR=str(root)))
        subprocess.run([str(exe)],check=True)

    def test_planner_controls_start(self):
        layout = plan()
        row = layout["objects"][0]
        def move(start):
            row.update(offset=start,guard_lo=start-4,guard_hi=start+row["payload_bytes"])
            row["requests"][0]["rdram_offset"]=start
        move(layout["total_bytes"]+16)
        layout["total_bytes"]+=3616
        arm = bind(native_keep=layout)
        self.assertIn(f"3072u,{row['offset']}u,3584u", generate(arm))
        self.assertNotEqual(arm.extents[0].start,bind().extents[0].start)
        for start in (0,17,3616,layout["total_bytes"]):
            move(start)
            with self.assertRaises(ValueError):
                bind(native_keep=layout)
        with self.assertRaises(ValueError):
            jd.spec_from_ledger(dict(exclusive_rank_map=dict(native=["router"])))

    def test_bad_fragment(self):
        for key in ("rdram_offset", "lba", "valid_bytes", "sectors", "skip"):
            layout=plan()
            layout["objects"][-1]["requests"][1][key]+=1
            with self.subTest(key=key), self.assertRaises(ValueError):
                bind(native_keep=layout)
        self.assertEqual(len(bind().ranges(NM)),37)

    def test_grant(self):
        arm = bind()
        self.assertEqual((len(arm.extents),arm.size), (37,981088))
        self.assertEqual(sum(len(e.jobs) for e in arm.extents),49)
        arm.verify(NM)
        pinned = bind(grant=jd.landing(NM))
        trace = NM.replace("80340000","80500000").replace("8042f860","805ef860")
        arm.verify(trace)
        for bad in (trace, NM+"80341000 00010000 b je_buffer\n",
                    NM.replace("8042f860","807f0010"), NM.replace("000ef860","000ef850")):
            with self.assertRaises(ValueError):
                pinned.verify(bad)
        with self.assertRaises(ValueError):
            jd.offer({"rdram_dense":{},"warm_router":{}}, {},None,True)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
