"""Exercise emitted ordinary transfer code with the real route binder and executor."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import build
from live_resident_build import LOOKUP
from mixed_build import deployed_lookup
from resident_attention_build import edit

HERE = Path(__file__).resolve().parent

HARNESS = r"""
static bool lookup(void *ctx, unsigned layer, enum v8a_role role, unsigned expert,
                   unsigned row, struct v8a_band *out)
{
    (void)ctx;
    struct v8_band b;
    if (v8_lookup(layer,role==V8A_GATE ? V8_GATE : V8_UP,expert,row,&b)) return false;
    *out=(struct v8a_band){.sector=b.sector,.valid=b.valid_bytes,.padded=b.padded_bytes,
                          .format=b.format,.cols=b.cols,.rows=b.rows};
    return true;
}
static unsigned projects, releases, downs;
static bool read_band(void *unused, const struct v8x_batch *batch, const struct v8x_op *op,
                      const void **payload)
{
    (void)unused; (void)batch;
    owner=5;
    int rc=v8_image_c_read_sectors(&controller,V8C_PACKED_FIRST+op->image_offset/512,
                                  op->backing_bytes/512,decoder);
    owner=0;
    *payload=decoder;
    return !rc;
}
static bool project(void *unused, const struct v8x_batch *batch, const struct v8x_op *op,
                    unsigned i, const void *payload)
{
    (void)unused;
    assert(i<batch->count && payload==decoder && staged==0 && !clean && tuple==V8C_BOOT);
    assert(decoder[127]==pattern((V8C_PACKED_FIRST-V8C_FIRST)*512+op->image_offset+127));
    ++projects;
    return true;
}
static bool release(void *unused, const struct v8x_op *op)
{ (void)unused; (void)op; ++releases; return true; }
static bool drain(void *unused, const struct v8x_batch *batch)
{ (void)unused; (void)batch; return true; }
static bool down(void *unused, const struct v8x_batch *batch)
{ (void)unused; (void)batch; ++downs; return true; }

static void wave(const struct v8a_route *route, unsigned expected, bool hit)
{
    static struct v8x_storage storage;
    const uint32_t position=1;
    struct v8x_live live={route,&position,1,1};
    struct v8x_template order;
    for (unsigned i=0; i<V8X_BANDS; ++i) order.band[i]=i/2+8*(i%2);
    const struct v8a_ram ram={decoder,sizeof decoder,true};
    const struct v8x_grant grant={&ram,NULL,1,0,V8C_PACKED_COUNT*512,false};
    const struct v8x_callbacks cb={lookup,read_band,project,release,drain,down};
    struct v8x_plan plan;
    assert(v8x_bind_live(&plan,&storage,&order,&live,&grant,0,
                         (struct v8x_first_ids){1,1,1,1},&cb,NULL)==V8X_OK);
    unsigned reads=posted, joins=consumed, uses=projects, done=downs;
    assert(__wrap_v8x_execute(&plan,&live,&grant,&cb,NULL)==V8X_OK);
    assert(lr_wave.active && lr_wave.joined && lr_wave.expert==expected);
    assert(lr_slots[0].ready==hit);
    assert(posted-reads==64u-hit && consumed-joins==64 && projects-uses==64 && downs-done==4);
    lr_finish_wave(); /* Model the production caller after its actual fold. */
    assert(!lr_wave.active && lr_slots[0].ready && lr_slots[0].expert==expected);
}
int main(void)
{
    reset_mock(NORMAL);
    expect_direct=true;
    assert(!v8_image_c_begin(&controller));
    const struct v8a_route seed={.layer=0,.expert={2,4,8,10}};
    const struct v8a_route keep={.layer=0,.expert={0,2,7,9}};
    const struct v8a_route replace={.layer=0,.expert={3,6,8,10}};
    wave(&seed,2,false);
    wave(&keep,2,true);
    wave(&replace,3,false);
    assert(lr_fills==2 && lr_hits==1 && lr_replaced==1 && releases==192);
    assert(!v8_image_c_finish(&controller));
    assert(controller.quiesced && !lr_slots[0].ready && !lock && cart_irq && pi_irq);
    reset_mock(NORMAL);
    assert(!v8_image_c_begin(&controller));
    int reason=setjmp(retained);
    if (!reason) {
        fault=PI_ERROR;
        wave(&seed,2,false);
        assert(false);
    }
    assert(reason==100 || reason==113);
    assert(!controller.quiesced && lock && !lr_slots[0].ready && lr_wave.requested);
    puts("Emitted ordinary controller: 192 joined reads, 192 consumers, 12 down calls; fill, hit, eviction and retained PI fault");
}
"""


def mock_source():
    source = (build.CORE / "test_v8_image_c.c").read_text().split("static void transfer(", 1)[0]
    source = source.replace("#ifdef V8C_ENABLE_PACKED", "#if 0")
    source = edit(source, "static struct v8_image_c ctx;", "static struct v8_image_c controller;\n#define ctx controller")
    source = edit(source, "static uint32_t tuple,", "static uint32_t cart_lba, stage_cart;\nstatic uint32_t tuple,")
    source = edit(source, "static uint8_t out[70000];", "void *tbmd_packet(void) { return decoder; }")
    source = edit(source, "default: assert(a==V8C_CART-4 || a==V8C_CART+sizeof landing); return 0xa55a;",
                  "default: return a ^ 0xa55a;")
    source = edit(source, "assert(lock && arg0==V8C_CART && v8c_admitted(sector,arg1));",
                  "assert(lock && (arg0==V8C_CART || arg0==LR_CART_BASE) && v8c_admitted(sector,arg1));\n"
                  "            stage_cart=arg0;\n            if (arg0==LR_CART_BASE) cart_lba=sector;")
    source = edit(source, "n==staged*512 && !clean", "n==(staged ? staged*512 : LR_BYTES) && !clean")
    source = edit(source, "src==V8C_CART && v8c_landing(p,n) && n==staged*512",
                  "src==(staged ? stage_cart : LR_CART_BASE) && v8c_landing(p,n) && "
                  "n==(staged ? staged*512 : LR_BYTES)")
    source = edit(source, "pattern((sector-V8C_FIRST)*512+i)",
                  "pattern(((staged ? sector : cart_lba)-V8C_FIRST)*512+i)")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cart-base", default="0x10100800")
    args = parser.parse_args()
    source = subprocess.check_output([sys.executable, "-B", str(HERE / "live_resident_build.py"),
                                      "emit", "--candidate-cart-base", args.cart_base], text=True)
    controller = source[source.index("#ifndef T64_V8_IMAGE_C_H"):source.index("#ifdef TB_PACKED_EXECUTOR",
                        source.index("static inline int v8_image_c_finish("))]
    wrapper = source[source.index("extern bool lr_gate_source("):
                     source.index("extern bool __real_tb_pk_project(")]
    test = mock_source().replace('#include "v8_image_c.h"',
                                 "#define V8C_ENABLE_PACKED\n" + controller)
    test += '\n#undef ctx\n#include "v8_live_bind.h"\n' + deployed_lookup() + LOOKUP
    test += """\nstatic uint32_t mock_sp=1;
#define SP_STATUS (&mock_sp)
#define SP_STATUS_HALTED 1u
#define SP_STATUS_DMA_BUSY 2u
#define SP_STATUS_DMA_FULL 4u
static struct {unsigned calls,batches;} current;
""" + wrapper + HARNESS
    with tempfile.TemporaryDirectory(prefix="live-resident-", dir="/Volumes/sNVM/agent-work") as folder:
        exe = str(Path(folder) / "reader")
        subprocess.run(["cc","-std=gnu11","-Wall","-Wextra","-Werror","-Wno-unused-function",
                        "-Dv8x_execute=__real_v8x_execute","-I",str(build.CORE),
                        str(build.CORE / "v8_executor.c"),str(build.CORE / "v8_live_bind.c"),
                        "-x","c","-","-o",exe], input=test, text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
