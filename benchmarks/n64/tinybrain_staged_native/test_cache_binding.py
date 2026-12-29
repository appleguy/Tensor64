"""Exercise the real source emitter and typed reader with host controller primitives."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import joint_guest_build as guest
import planner_build
import projection_build
import test_roll
from test_roll_session import SESSION


class Emitted(Exception):
    pass


def emit(enabled, observed=False):
    _, flags = planner_build.options(planner_build.DEFAULT.with_name("control.json"))
    source = []
    def remote(*args, data=None, **kwargs):
        if args[0]=="zhash":
            assert args[1]==projection_build.BIN
            return projection_build.DIGEST
        if "build/native.o" in args:
            source.append(data)
            raise Emitted()
    args = [guest.__file__, *flags, "--output", "/Volumes/NVM/T64-build/host-only-cache"]
    if enabled:
        args.append("--planned-split-cache")
    if observed:
        args.append("--observe")
    # Stop at native.c. The host emitter has no SDK binaries for the selected
    # Q4 and strip programs. test_q6_strip_binding covers the assembler path.
    with patch.object(sys, "argv", args), patch.object(guest.build, "remote", remote), \
         patch("joint_imem_v8.assemble_payload"), \
         patch.dict(guest.build.EXTRA, clear=True), redirect_stdout(io.StringIO()):
        try:
            guest.main()
        except Emitted:
            return source[0]
    raise AssertionError("source emitter did not reach native.c")


def between(source, start, end):
    offset = source.index(start)
    return source[offset:source.index(end, offset)]


def host_model(source):
    hooks = between(source, "#ifndef JCB_TEST_OPS", "#define V8C_SPLIT_POST_WRITE(t)")
    hooks += next(line+"\n" for line in source.splitlines()
                  if line.startswith("#define V8C_SPLIT_POST_WRITE(t)"))
    body = between(source, "/* Dense cold V8 binding.", "static int js_run(")
    bundle = planner_build.DEFAULT.parent
    split = json.loads((bundle / "whole_split.json").read_text())
    cold = json.loads((bundle / "whole_cold.json").read_text())
    group, = (g for g in cold["groups"] if g["role"] == "head")
    chunk = [c for c in split["chunks"] if c["id"] == group["id"]][-1]
    first, count = chunk["first"], chunk["count"]
    sizes = [p["pi_bytes"] for p in group["requests"][first:first+count]]
    assert len(set(sizes)) > 1
    header = Path(guest.HERE / "joint_guest_consumer.h")
    data = f"""
#include "{header}"
enum {{ BASE = {split["landing"][0]}u, GRANT = {split["landing"][1]-split["landing"][0]}u,
       FIRST = {first}, COUNT = {count} }};
static const unsigned sizes[]={{ {",".join(map(str,sizes))} }};
"""
    ctl = SESSION.split("static void serial(")[0].replace(
        "static _Alignas(64) unsigned char ram[2][65536];",
        "static void *ram[]={ (void *)(uintptr_t)BASE, (void *)(uintptr_t)(BASE+GRANT+64) };")
    return data + """
#define JCB_TEST_OPS 1
#define V8C_ROLL_PLANNED 1
#define V8C_ROLL_SPLIT 1
""" + hooks + ctl + r"""
#define MR_SP_JOINED (sp_status == SP_STATUS_HALTED)
static struct { unsigned phase, visited; } rh;
static struct { unsigned visited; } rq;
static struct { unsigned next; } mr_wave;
static unsigned sc_previous[2], jvs_bytes;
static struct dc_bin { unsigned calls,bytes,indexed; uint64_t ticks; } dc_bins[1][3];
static void dc_account(unsigned code, unsigned bytes, unsigned ticks) {
    assert(code==0);
    ++dc_bins[0][code].calls;
    dc_bins[0][code].bytes+=bytes;
    dc_bins[0][code].ticks+=ticks;
}
struct jc_packet { unsigned lba, bytes, source; };
struct jc_stream { struct jc_packet *packets; unsigned count; };
static struct jc_packet packets[FIRST+COUNT];
static const struct jc_stream jc_attention={NULL,384};
static void mr_guard(struct v8_image_c *cx, unsigned slot, bool live) {
    (void)cx; (void)slot; (void)live;
}
static unsigned current, hits, fences;
static bool hit(void *ctx, enum jc_op op, uint32_t address, uint32_t bytes) {
    (void)ctx;
    bool post=hits%2;
    assert(op==(post ? JC_INV : JC_WBINV) && address==BASE && bytes==sizes[current]);
    assert(tuple==V8C_BOOT && !pi_status && !v8c_roll.held.key && v8c_roll.next.key);
    assert(sc_previous[0]==(post ? 0u : 3u) && sc_previous[1]==7);
    ++hits;
    return fault!=4 || !post;
}
static void fence(void *ctx) { (void)ctx; ++fences; }
static const struct jc_ops jcb_test_ops={hit,fence};
""" + body + r"""
static void run(void) {
    static const struct jc_stream stream={packets,FIRST+COUNT};
    js.chunk=js_head+js_head_index[FIRST];
    js.stream=&stream;
    js.kind=1;
    js.landing=ram[0];
    jcb_plan=jcb_select();
    assert(jcb_plan && jcb_plan->count==2*COUNT);
    v8c_roll_begin_pi(&c,ram[0],GRANT,ram[1],GRANT);
    for (current=0;current<COUNT;current++) {
        unsigned i=FIRST+current, key=i+1+jc_attention.count;
        packets[i]=(struct jc_packet){hb+current*128,sizes[current],hs+current*65536};
        struct v8c_roll_transfer t={key,packets[i].lba,sizes[current]/512,
                                    packets[i].source,ram[0]};
        if (fault==2) t.key++;
        if (fault==3) {
            t.sectors--;
            packets[i].bytes-=512;
        }
        v8c_roll_split_submit(&c,&t);
        v8c_roll_split_ready(&c,&t);
        js.wanted=current;
        sc_previous[0]=3;
        while (js.chunk->actions[js.cursor.next].opcode!=JG_PI_ISSUE) js.cursor.next++;
        if (fault==1) sp_status=SP_STATUS_DMA_BUSY;
        if (fault==2) {
            /* Controller tuple stays valid. Inject the wrong cache key
             * through the current reader context instead. */
            js.kind=2;
            v8c_roll_split_start(&c,&t);
        } else
            assert(js_step(&c,&js.chunk->actions[js.cursor.next])==JG_DONE);
        js.cursor.next++;
        assert(js_step(&c,&js.chunk->actions[js.cursor.next])==JG_DONE);
        assert(v8c_roll.held.key==key && !sc_previous[0] && dc_bins[0][0].calls==current+1);
        assert(dc_bins[0][0].ticks==c.cache_ticks && dc_bins[0][0].bytes==jvs_bytes);
        v8c_roll_split_release(&c,&t);
    }
    assert(jc_done(&jcb_cursor,jcb_plan) && hits==2*COUNT && fences==hits);
    assert(!dc_bins[0][0].indexed && !v8c_roll_split_owned());
    v8c_roll_finish(&c);
}
int main(void) {
    for (fault=0;fault<=4;fault++) {
        irq=pi_irq=epoch=pi_status=on=head=tail=polls=starts=stops=hits=fences=jvs_bytes=0;
        sp_status=SP_STATUS_HALTED; tuple=V8C_BOOT; mode=0x5b00;
        v8c_roll=(struct v8c_roll_state){0};
        c=(struct v8_image_c){.active=true,.acquired=true};
        jcb_cursor=(struct jc_cursor){0};
        js.cursor.next=0;
        dc_bins[0][0]=(struct dc_bin){0};
        sc_previous[1]=7;
        int reason=setjmp(failed);
        if (!reason) { run(); assert(!fault && stops==1); }
        else {
            assert(fault && reason==(fault==4 ? 277 : 276));
            assert(v8c_roll.next.key && !v8c_roll.held.key && !stops && on && c.acquired);
            assert(c.armed==(fault==4) && c.armed==c.restored && !dc_bins[0][0].calls);
            assert(hits==(fault==4 ? 2 : 0));
        }
    }
}
"""


class TestBinding(unittest.TestCase):
    def test_emitted_split_reader(self):
        baseline = emit(False)
        self.assertIn("#define V8C_SPLIT_PREPARE dc_prepare", baseline)
        self.assertNotIn("static bool jcb_boundary", baseline)
        native = emit(True)
        self.assertNotIn("#define V8C_SPLIT_PREPARE dc_prepare", native)
        self.assertIn("if (code && (code&3u)<2) ++sc_uses", native)
        self.assertNotIn("if (code && (code&3u)<2) ++sc_uses", baseline)
        self.assertIn("jc_cache_step(&jcb_cursor", native)
        self.assertIn("if (!jc_done(&jcb_cursor,jcb_plan))", native)
        test_roll.TestRoll.run_model(self, host_model(native))

    def test_observer_composes(self):
        source = emit(True, observed=True)
        callback = between(source, "static int js_step(", "static int js_run(")
        self.assertLess(callback.index("v8c_roll_split_join(c,&t);"),
                        callback.index("++observed->joined;"))
        self.assertIn("jcb_account(&t,c->cache_ticks-before);", callback)


if __name__ == "__main__":
    unittest.main(verbosity=2)
