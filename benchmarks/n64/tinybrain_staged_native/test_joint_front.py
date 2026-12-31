"""Exercise actual compiled front cursor on ordinary1's primary-only serial issue order."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from codesign.tick_e2e import whole_selection
import joint_placement_v8 as placement
import joint_queue_v8 as queue


def emit(base, front, grant=None):
    """Change only the placement, selector and four-page envelope in memory."""
    import planner_build
    import joint_guest_build as guest
    import projection_build as projection
    inputs = {k:(base.parent/p).resolve() for k,p in json.loads(base.read_text())["inputs"].items()}
    policy = json.loads(inputs["placement"].read_text())
    policy["placement"] = front
    decision = policy["selection"]
    decision["rows"][decision["index"]]["slots"] = len(front["slots"])
    rule = whole_selection.bind(policy,len(front["layers"][0]["slots"]))
    policy["placement_rule"] = rule
    full = json.loads(inputs["whole-schedule"].read_text())
    envelope = {k:full[k] for k in ("image","rolling_domain","rolling_pages")}
    envelope["front"] = front["front"]
    choices = json.loads(inputs["kernel-choices"].read_text())
    path = base.with_name("front-queue.json")
    choices["queue_envelope"] = str(path)
    replacements = {inputs["placement"]:json.dumps(policy), inputs["placement-policy"]:whole_selection.emit(rule),
                    inputs["kernel-choices"]:json.dumps(choices), path:json.dumps(envelope)}
    if grant is not None:
        grant_path = base.with_name("front-grant.json")
        replacements[grant_path] = json.dumps(grant)
    text, raw = Path.read_text, Path.read_bytes
    def read(p, *args, **kw):
        return replacements[p.resolve()] if p.resolve() in replacements else text(p,*args,**kw)
    def data(p):
        return replacements[p.resolve()].encode() if p.resolve() in replacements else raw(p)
    def guard(*args,**kw):
        assert args == ("zhash",projection.BIN), args
        return projection.DIGEST
    class Generated(Exception):
        pass
    def stop(*,adapt,**kw):
        unit = guest.build.HERE/"native.c"
        raise Generated(adapt(unit, guest.build.source(unit)))
    with patch.object(Path,"read_text",read), patch.object(Path,"read_bytes",data), \
            patch.object(guest.build,"remote",side_effect=guard), patch.object(guest.build,"build",stop), \
            patch.dict(os.environ,{"T64_Q6D_PAIR":"1"}), contextlib.redirect_stdout(io.StringIO()):
        _,flags = planner_build.options(base)
        if grant is not None:
            flags = [*flags, "--placement-grant", str(grant_path)]
        with patch.object(sys,"argv",["test",*map(str,flags),"--observe",
                                      "--output","/Volumes/NVM/T64-build/host-only"]):
            try:
                guest.main()
            except Generated as result:
                return result.args[0]
    raise AssertionError("missed native transform")


def host(native):
    def section(first,last):
        start=native.index(first)
        return native[start:native.index(last,start)]
    # Keep generated rank/manifest, rolling controller, cursor and caller.
    # Only the device acknowledgments and clock reads are supplied below.
    return r"""
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <setjmp.h>
#define MR_SP_JOINED sp_idle
#define JP_PHASES 8
#define V8X_RANKS 4
#define V8X_TILE 32
#define V8C_ROLL_PREFETCH 1
#define V8C_ROLL_SESSION 1
#define V8C_ROLL_PLANNED 1
#define V8C_CART 0x12000200u
#define V8R_SIZE 0x7000u
#define V8C_PACKED_FIRST MRD_IMAGE_LBA
#define V8C_MODE 1
#define V8C_BOOT 0
#define V8C_PWD0 1
#define JVD_RAMS 2
#define JVR_PI_RAMS 2
#define PI_STATUS (&status_word)
#define MEMORY_BARRIER()
struct v8x_batch { unsigned expert,count,down_id; };
struct v8x_plan { unsigned layer,count,positions; struct v8x_batch *batches; };
static struct v8_image_c {
    unsigned failure,armed,calls,sectors,restored,stages,last_mode,first_pi;
    unsigned cache_ticks,arm_ticks,pi_ticks,join_ticks,restore_ticks,sd_ticks,select_ticks;
} controller;
static struct {unsigned phase;} rh;
static unsigned sp_idle=1,owner,status_word,pwd,landing,hp_second[1],corrupt,expect_fault;
static unsigned issued_lba, issued_cart, pi_cart;
static jmp_buf back;
static void v8c_retain(struct v8_image_c *c, unsigned code) {
    if (code==expect_fault) longjmp(back,1);
    fprintf(stderr,"unexpected retained fault %u phase %u\n",code,rh.phase);
    abort();
}
static unsigned v8c_peek(struct v8_image_c *c,unsigned a) {
    return a==V8C_MODE ? 0x5b060000 : a==corrupt;
}
""" + section("enum { MR_COUNT=", "static int mr_address(") + section(
        "static void mr_join(int", "#define V8C_AHEAD_DOWN") + section(
        "static inline void mr_choose(", "#define MR_SP_JOINED") + section(
        "static bool mr_bind(", "static void mr_report(") + section(
        "#define V8R_CREDITS 4u", "#elif V8R_CREDITS") + section(
        "struct v8c_roll_page {", "static inline bool v8r_reserved(") + r"""
static struct { unsigned chunk; } js;
static struct { unsigned reads; } current, clocks[1][8];
static unsigned phase_index;
void *tbmd_packet(void) { return &landing; }
#define v8c_roll_split_owned() 0
#define v8c_hp_pending() 0
#define v8c_ahead_pending() 0
#define v8c_roll_check(c) assert(!v8c_roll.ram && !pwd)
#define v8c_clock() 0
#define v8c_admitted(l,n) 1
#define v8c_roll_refresh(c,t)
#define v8c_tune(mode) (pwd=(mode))
#define v8c_tuple() pwd
#define v8c_idle(c)
#define dc_prepare(ram,n) 0
#define dc_account(a,b,c)
#define tbmt_read_begin()
#define tbmt_read_end()
#define packet_ready(c,ram,n) assert(!pwd)
#define dma_read_raw_async(ram,cart,n) (status_word=1,pi_cart=(cart))
static void v8c_roll_post(struct v8_image_c *c,unsigned l,unsigned n,unsigned cart,bool hint) {
    assert(!pwd); issued_lba=l; issued_cart=cart; ++v8c_roll.posted;
}
static void v8c_roll_observe(struct v8_image_c *c,unsigned n,bool drain) {
    assert(!pwd && n<=v8c_roll.posted); v8c_roll.head=v8c_roll.posted;
}
""" + section("static inline void v8c_roll_submit_next(", "#if defined(V8C_ROLL_CONTINUE)") + section(
        "#define JG_ROLLING_SD", "static const struct jg_action jg_head_one") + section(
        "enum { JV_GATE=1", "static struct jv_counts") + section(
        "static void jv_begin(unsigned kind", "static const struct jg_action mx_hit_rows_0") + section(
        "#define JVR_CREDIT 4u", "static void jvr_grants") + section(
        "static void jvs_boundary(void)\n{","static struct jo_phase jo_edges") + section(
        "static unsigned mf_first;", "static void jvr_report") + r"""
static int jv_step(void *ctx,const struct jg_action *a) { return jvr_step(a); }
""" + section("static const void *jv_read(void *ctx,unsigned request)\n{",
              "static const struct jg_action jg_q_serial") + r"""
static void wave(unsigned phase,unsigned first,unsigned next) {
    struct v8x_batch batches[]={{first,1,1},{next,1,1},{7,1,1},{14,1,1}};
    struct v8x_plan demand={0,4,1,batches};
    rh.phase=phase; mr_layers=0;
    assert(mr_bind(&demand));
    for (unsigned i=0;i<4;i++) {
        unsigned e=batches[i].expert,slot=mr_wave.slot_by_expert[e];
        bool valid=mr_ready[slot]==e;
        jvr_begin(batches+i);
        for (unsigned b=0;b<MR_BANDS;b++) {
            owner=b<16 ? 5 : 7;
            struct mrd_transfer packet;
            assert(mrd_lookup(0,e,b,&packet));
            unsigned source=b<mf_length[slot] ? mr_base[slot]+packet.offset :
                            b==16 ? mf_down[slot].base : 0;
            unsigned old=v8c_roll.posted;
            const void *payload=jv_read(NULL,b);
            assert(payload==tbmd_packet() && v8c_roll.grant[0].key && !pwd);
            assert(pi_cart==(source ? source : v8c_roll_source(b%4)));
            assert(v8c_roll.posted==old+!(valid && source));
            if (old!=v8c_roll.posted) assert(issued_lba==packet.lba && issued_cart==pi_cart);
            jv_release(NULL);
            assert(v8c_roll.posted==v8c_roll.joined && !v8c_roll.grant[0].key);
        }
        jvs_boundary();
        assert(valid==(mr_ready[slot]==e));
    }
    if (phase==1) {
        sp_idle=0; expect_fault=178;
        if (!setjmp(back)) { mr_finish_wave(); abort(); }
        assert(mr_ready[0]==MR_EMPTY);
        sp_idle=1; expect_fault=0;
    }
    mr_finish_wave();
    assert(jvr_count[phase].pi==4*MR_BANDS && jvr_count[phase].use==4*MR_BANDS &&
           jvr_count[phase].release==4*MR_BANDS);
    assert(controller.armed==controller.restored);
    printf("phase %u rank0 %u physical %u hits %u fills %u released %u\n",phase,mr_reserved[0],
           jvr_count[phase].posted,rx_count[phase].hits,rx_count[phase].fills,jvr_count[phase].release);
}
int main(void) {
    v8c_roll.owner=&controller;
    v8c_roll.grant[0]=(struct v8c_roll_grant){&landing,65536,0};
    mr_session(&controller,false);
    wave(1,5,3);
    assert(mr_reserved[0]==3 && mr_reserved[23]==23 && mr_ready[23]==MR_EMPTY);
    wave(2,23,3);
    assert(mr_ready[23]==23 && rx_count[2].fills==mf_length[23]);
    wave(3,23,3);
    assert(!rx_count[3].fills && rx_count[3].hits==rx_count[2].hits+mf_length[23]);
    mr_session(&controller,true); mr_session(&controller,false);
    jvr_count[1]=(struct jvr_count){0}; rx_count[1]=(struct rx_counts){0};
    wave(1,5,6);
    assert(mr_reserved[0]==5 && mr_ready[0]==5 && mf_down[0].base);
    corrupt=mf_down[0].base-4; expect_fault=177;
    if (!setjmp(back)) { mr_guard(&controller,0,true); abort(); }
    assert(v8r_peak==1 && v8r_used==15);
    return 0;
}
"""


class FrontReader(unittest.TestCase):
    def run_cursor(self, native):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as work:
            exe=Path(work)/"front"
            subprocess.run(["cc","-std=c11","-x","c","-","-o",str(exe)],input=host(native),
                           text=True,env=dict(os.environ,TMPDIR=work),check=True)
            subprocess.run([str(exe)],check=True)

    @unittest.skipUnless(os.getenv("T64_FRONT_ROOT"),"optional conditional USB fixture")
    def test_bounded_tx(self):
        root=Path(os.environ["T64_FRONT_ROOT"]).resolve()
        base=root/"ordinary1"/"solve"/"bundle.json"
        desc=json.loads((base.parent/json.loads(base.read_text())["inputs"]["model-description"]).read_text())
        plan=json.loads(Path(os.getenv("T64_FRONT_PLAN",root/"FULL-MEMORY-USB.json")).read_text())
        cart=plan["cases"][plan.get("conditional_case_id",plan["selected_case_id"])]["cart"]
        lo,hi=placement.USB_WINDOW
        for interval in (None,(lo-512,hi),(lo,hi+512),(lo+512,hi)):
            with self.assertRaises(ValueError):
                placement.front_placement(cart,desc,bounded_tx=interval)
        front=placement.front_placement(cart,desc,bounded_tx=(lo,hi))
        policy=Mock()
        policy.read_text.return_value=json.dumps(front)
        with self.assertRaisesRegex(ValueError,"independent bounded TX"):
            placement.load(policy,description=desc)
        arm=placement.load(policy,description=desc,bounded_tx=(lo,hi))
        self.assertTrue(arm.bounded_tx)
        self.assertTrue(lo < arm.slots[0].base < hi)
        grant={key:front[key] for key in ("address_space","publication","windows","exclusions","bounded_tx")}
        external=Mock()
        external.read_text.return_value=json.dumps(grant)
        self.assertEqual(arm,placement.load(policy,description=desc,grant_path=external))
        for bad in [dict(grant,bounded_tx=[lo,hi+512]),
                    dict(grant,windows=[*grant["windows"],[lo-512,lo]]),
                    dict(grant,windows=[w for w in grant["windows"] if w!=[lo,hi]]),
                    *[dict(grant,exclusions=[w for w in grant["exclusions"] if tuple(w)!=flank])
                      for flank in placement.USB_FLANKS]]:
            external.read_text.return_value=json.dumps(bad)
            with self.assertRaises(ValueError):
                placement.load(policy,description=desc,grant_path=external)
        native=emit(base,front,grant)
        guards=native[native.index("#define MRP_FULL_FRONT 1"):]
        guards=guards[:guards.index("#endif",guards.index("#if !defined(T64_PACKED_FRONT_USB_BOUND)"))+6]
        for packed,usb in ((0,0),(0,1),(1,0),(1,1)):
            result=subprocess.run(["cc","-E","-x","c",f"-DT64_PACKED_FRONT_BOUND={packed}",
                                   f"-DT64_PACKED_FRONT_USB_BOUND={usb}","-"],input=guards+"\n",
                                  text=True,capture_output=True)
            self.assertEqual(result.returncode==0,bool(packed and usb),result.stderr)
        self.run_cursor(native)

    def test_queue(self):
        schedule = dict(rolling_pages=[0x12000800+i*0x8000 for i in range(4)],
                        image="packed", rolling_domain={})
        with self.assertRaises(ValueError):
            queue.envelope(schedule,schedule)
        full=dict(schedule,front=placement.FRONT)
        self.assertEqual(queue.envelope(schedule,full),schedule["rolling_pages"])
        with self.assertRaises(ValueError):
            queue.envelope(full,dict(full,image="different"))
        with self.assertRaises(ValueError):
            shifted=dict(full,rolling_pages=[0x107c8800]*4)
            queue.envelope(shifted,shifted)

    @unittest.skipUnless(os.getenv("T64_FRONT_ROOT"),"optional linked ordinary + full-memory manifest")
    def test_live(self):
        root=Path(os.environ["T64_FRONT_ROOT"]).resolve()
        base=root/"ordinary1"/"solve"/"bundle.json"
        desc=json.loads((base.parent/json.loads(base.read_text())["inputs"]["model-description"]).read_text())
        doc=json.loads((root/"FULL-MEMORY.json").read_text())
        cart=doc["cases"][doc["selected_case_id"]]["cart"]
        front=placement.front_placement(cart,desc)
        self.assertNotIn("host_only_replay",json.dumps(front))
        grant = {k:front[k] for k in ("address_space","publication","windows","exclusions")}
        path = Mock()
        path.read_text.return_value = json.dumps(grant)
        self.assertTrue(placement._front(front,desc,path).sidecars)
        side = front["down_sidecar"][0]
        lo,hi = side["guard_lo"],side["guard_hi"]+4
        cut = []
        for a,b in grant["windows"]:
            if a<=lo and hi<=b:
                cut.extend([[x,y] for x,y in ((a,lo),(hi,b)) if x<y])
            else:
                cut.append([a,b])
        for narrower in (dict(grant,windows=cut),
                         dict(grant,exclusions=[*grant["exclusions"],[hi-4,hi]])):
            path.read_text.return_value = json.dumps(narrower)
            with self.assertRaisesRegex(ValueError,"grant"):
                placement._front(front,desc,path)
        native=emit(base,front)
        self.assertIn(",QUEUE,active=",native)
        self.assertIn("#if !defined(T64_PACKED_FRONT_BOUND)",native)
        self.assertNotIn("#define T64_PACKED_FRONT_BOUND",native)
        self.assertNotIn("T64_PACKED_FRONT_USB_BOUND",native)
        self.run_cursor(native)
        for change in [dict(rank=2),dict(prefix_packets=3),dict(guard_hi=0)]:
            rows=cart["expert_front_policy"]["slots"]
            old=rows[0]
            rows[0]=dict(old,**change)
            with self.assertRaises(ValueError):
                placement.front_placement(cart,desc)
            rows[0]=old
        for change in [dict(guard_hi=0),dict(down_ordinal=1)]:
            s=cart["down_sidecar"]
            with self.assertRaises(ValueError):
                placement.front_placement(dict(cart,down_sidecar=[dict(s[0],**change)]+s[1:]),desc)


# Author · Console active_runtime · GPT-6 · session ID unavailable.
