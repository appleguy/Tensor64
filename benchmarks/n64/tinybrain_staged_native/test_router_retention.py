"""Run the planned LIST controller with the register model, without an SDK or cart."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import joint_ring_v8
import joint_router_resident
import test_roll
from test_roll_session import SESSION

DEV = test_roll.HERE/"development/v6"


def inputs():
    return (json.loads((DEV/"description_v8.json").read_text()),
            json.loads((DEV/"whole_compact.json").read_text()))


def synthetic():
    desc, schedule = inputs()
    layers = desc["layers"]
    def span(p, size):
        return dict(cart_base=p, padded_bytes=size, guard_lo=p-4, guard_hi=p+size,
                    release="quiesced_handback")
    def router(g):
        return dict(**span(0x12e00800+g["layer"]*0x13000,74240),
                    id=g["id"], layer=g["layer"], role="router", file_first_lba=15668224,
                    fragments=[dict(r,cart_offset=i*65536,padded_bytes=r["pi_bytes"])
                               for i,r in enumerate(g["requests"])])
    return dict(schema="tinybrain-all-front-v1", address_space="pi_bus", packed_image=desc["image"],
                packed_first_lba=16136448, sector_bytes=512, expert_layers=layers,
                cart_windows=[dict(start=0x12e00000,end=0x13800000)],cart_exclusions=[],
                experts_per_layer=desc["experts"],
                experts=[dict(**span(0x10100800+i*0x1000,2048),
                              layer=i//desc["experts"], expert=i%desc["experts"])
                         for i in range(layers*desc["experts"])],
                native=[router(g) for g in schedule["groups"] if g["role"]=="router"])


def model(layout, pages):
    # Reuse the real session model up to its canned workload. Change only
    # the model's expected descriptor destinations, PI sources and guard fault.
    harness = SESSION.split("static void serial(")[0]
    harness = harness.replace('#include "v8_image_c_roll.h"', r"""
#include "v8_image_c_roll.h"
#include "v8_image_c_router.h"
static unsigned expected_lba,expected_source,expected_bytes;
static bool corrupt;
""")
    harness = harness.replace("p[3]==V8C_FIRST", "p[3]==expected_lba")
    harness = harness.replace("else if (source==hs)", """else if (source==expected_source) {
                assert(p[3]==expected_lba && p[2]==expected_bytes);
            } else if (source==hs)""")
    harness = harness.replace("return a;", "return a^(corrupt && a==base[0]+74240);")
    harness = harness.replace("if (a==hs) assert", """if (a==expected_source) {
        assert(head==tail && n==expected_bytes && p==ram[0]);
    } else if (a==hs) assert""")
    controller = (test_roll.HERE.parent/"tinybrain"/"v8_image_c_roll.h").read_text()
    grants = [(a-4,a+0x7004) for a in pages]
    controller,_,_ = joint_ring_v8.lower_pages(controller,SimpleNamespace(slots=[]),pages,grants=grants)
    harness = harness.replace('#include "v8_image_c_roll.h"', controller)
    declarations = joint_router_resident.emit(*inputs(),layout)
    return ("#define V8C_ROLL_PLANNED 1\n" + declarations +
            "static const uint32_t *base=v8c_router_bases;\n" + harness + DRIVER)


DRIVER = r"""
static void visit(unsigned phase,unsigned layer,unsigned part) {
    unsigned src=V8C_CART, n=part?17:128, b=v8c_router_parts[layer][0].lba+part*128;
    bool hit=false;
    expected_source=base[layer]+part*65536;
    expected_bytes=n*512;
    expected_lba=b;
    unsigned before=tail;
    v8c_router_grant(&c,phase,layer,part,V8C_FIRST,b,n,ram[0]);
    assert(v8c_router_pending());
    if (fault==21) v8c_roll_native(&c,V8C_FIRST,1,ram[0]);
    if (fault==22) v8c_router_finish(&c);
    v8c_router_begin(&c,b,n,ram[fault==23],&src,&hit);
    assert(src==expected_source && head==tail && hit==(phase>1));
    assert(tail==before+!hit);
    if (phase==1) assert(!(v8c_router.ready&(1u<<layer)));
    ++c.armed;
    v8c_tune(V8C_PWD0);
    dma_read_raw_async(ram[0],src,n*512);
    v8c_idle(&c);
    if (fault!=24) v8c_tune(V8C_BOOT);
    c.last_mode=mode<<16;
    if (fault==25 && part) ++epoch;
    if (fault==26 && part) corrupt=true;
    v8c_router_end(&c,b,n,src+(fault==27));
    ++c.calls; ++c.restored;
    assert(!v8c_router_pending());
    assert(!!(v8c_router.ready&(1u<<layer))==(part || hit));
}

static void run(void) {
    unsigned b[12]; memcpy(b,base,sizeof b);
    v8c_roll_begin_pi(&c,ram[0],65536,ram[1],65536);
    if (fault==1) b[0]=0;
    if (fault==2) b[0]=b[1];
    if (fault==3) b[0]=V8C_CART+0x600;
    if (fault==4) b[0]=0x10800800;
    if (fault==5) b[0]=0x12d95000;
    if (fault==6) b[0]=0x137ff800;
    if (fault==7) b[0]+=512;
    if (fault==8) b[0]=0xfffff800;
    if (fault==9) b[0]=v8c_roll_source(0);
    if (fault==11) {
        struct v8c_router_range guard={b[0]+74240,b[0]+74244};
        v8c_router_bind(&c,b,&guard,1);
        assert(0);
    }
    if ((fault<=9 && fault) || fault==12 || fault==13)
        v8c_router_bind(&c,fault==12?NULL:b,v8c_router_excluded,fault==13?0:1);
    else v8c_router_bind_plan(&c);
    unsigned r=v8c_router_parts[0][0].lba;
    if (fault>=14 && fault<=20) {
        v8c_router_grant(&c,fault==14?2:1,fault==15,fault==16,
            fault==17?V8C_PACKED_FIRST:V8C_FIRST,r+(fault==18?144:0),
            fault==18?7:(fault==19?17:128),fault==20?NULL:ram[0]);
        assert(0);
    }
    for (unsigned phase=1;phase<=4;phase++) {
        for (unsigned i=0;i<12;i++) {
            visit(phase,i,0);
            if (fault==28) v8c_router_finish(&c);
            if (fault==29) visit(phase,1,1);
            visit(phase,i,1);
        }
        /* The FFN norm starts in the final router sector. The ordinary
         * ticket must still issue SD to scratch even after all hits. */
        expected_lba=r+144;
        v8c_roll_native(&c,expected_lba,7,ram[0]);
        unsigned before=tail;
        v8c_roll_serial_begin(&c,expected_lba,7,V8C_CART,false,ram[0]);
        assert(tail==before+1 && head==tail);
        ++c.armed;
        v8c_tune(V8C_PWD0);
        dma_read_raw_async(ram[0],V8C_CART,3584);
        v8c_idle(&c);
        v8c_tune(V8C_BOOT);
        c.last_mode=mode<<16;
        v8c_roll_serial_end(&c,expected_lba,7,V8C_CART);
        ++c.calls; ++c.restored;
    }
    if (fault==30) corrupt=true;
    v8c_router_finish(&c);
    assert(v8c_router.fills==24 && v8c_router.hits==72);
    assert(c.calls==100 && c.stages==28 && v8c_roll.singletons==28);
    assert(c.armed==c.restored && c.restored==c.calls);
    v8c_roll_finish(&c);
    assert(!on && !v8c_roll.owner && mode==0x5b00);
}

int main(void) {
    for (fault=0;fault<=30;fault++) {
        irq=pi_irq=epoch=pi_status=on=head=tail=polls=checkpoint=0;
        tuple=V8C_BOOT; mode=0x5b00; corrupt=false;
        c=(struct v8_image_c){.active=true,.acquired=true};
        memset(&v8c_roll,0,sizeof v8c_roll);
        memset(&v8c_router,0,sizeof v8c_router);
        int reason=setjmp(failed);
        if (!reason) { run(); assert(!fault); }
        else {
            assert(fault && on && v8c_roll.owner==&c && !v8c_router.finished);
            if (fault==10 || (fault>=21 && fault<=27))
                assert(v8c_router_pending() && !v8c_router.ready);
            if (fault==28 || fault==29) assert(!v8c_router.ready);
        }
    }
}
"""


class RouterRetention(unittest.TestCase):
    def test_session(self):
        pages = [0x107c0800,0x11fc0800,0x12000800,0x137f0800,
                 0x107c8800,0x107d0800,0x107d8800,0x107e0800]
        for count in (4, 8):
            test_roll.TestRoll.run_model(self, model(synthetic(),pages[:count]))

    def test_reject_manifest_alias(self):
        for case in ("ordinal", "role", "null", "grant", "file", "swap", "norm",
                     "missing", "duplicate rank", "collision"):
            desc,schedule = inputs()
            layout = synthetic()
            x,y = layout["native"][2],layout["native"][10]
            if case == "ordinal":
                x["layer"] = 10
            elif case == "role":
                x["role"] = "ffn_norm"
            elif case == "null":
                x["layer"] = None
            elif case == "grant":
                layout["cart_windows"] = []
            elif case == "file":
                x["file_first_lba"] = 16136448
            elif case == "swap":
                x["fragments"], y["fragments"] = y["fragments"], x["fragments"]
            elif case == "missing":
                layout["experts"].pop()
            elif case == "duplicate rank":
                layout["schema"] = "tinybrain-front-rank-slots-v1"
                layout["slots"] = layout.pop("experts")
                for slot in layout["slots"]:
                    slot["rank"] = slot.pop("expert")
                layout["slots"][1]["rank"] = 0
            elif case == "collision":
                layout["experts"][0].update(x,layer=0,expert=0)
            else:
                # Even matching schedule and solver corruption must fail.
                group = next(g for g in schedule["groups"] if g["id"]=="router.2")
                group["requests"][1]["lba"] = x["fragments"][1]["lba"] = 15803021
            with self.subTest(case=case), self.assertRaises(ValueError):
                joint_router_resident.emit(desc,schedule,layout)

    @unittest.skipUnless(os.environ.get("T64_ROUTER_MAP"), "optional deployed layout replay")
    def test_map(self):
        for filename in os.environ["T64_ROUTER_MAP"].split(os.pathsep):
            for name, layout in json.loads(Path(filename).read_text()).items():
                with self.subTest(filename=filename, name=name):
                    self.check_map(layout)

    def check_map(self, layout):
        rows = {n["id"]: n for n in layout["native"]}
        routers = [rows[f"router.{i}"] for i in range(12)]
        pages = [a+4 for a,b in layout["cart_exclusions"] if b-a==0x7008]
        for r in routers:
            p = r["cart_base"]
            self.assertEqual((p-4,p+74240),(r["guard_lo"],r["guard_hi"]))
            first = r["fragments"][0]["lba"]
            self.assertEqual([(f["lba"],f["sectors"],f["cart_offset"]) for f in r["fragments"]],
                             [(first,128,0),(first+128,17,65536)])
        test_roll.TestRoll.run_model(self,model(layout,pages))
