"""Stream a review-only changing-residency guest through the ordinary SDK build."""

import argparse
from functools import partial
from pathlib import Path
import sys

import build
from planned_resident_build import CART, WINDOWS
from resident_attention_build import attention, configure, check_lookup, edit

HERE = Path(__file__).resolve().parent
NAME = "tinybrain_live_resident"
STRIDE, BAND, LAYERS = 0x7400, 28672, 12
JOINED = "((*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))==SP_STATUS_HALTED)"

BINDING = r"""
extern bool lr_gate_source(unsigned layer, unsigned expert, uint32_t *lba);

static bool lr_bind(const struct v8x_plan *p)
{
    if (lr_wave.active || !p || p->layer>=LR_LAYERS || !p->batches ||
        p->count<4 || p->count>24 || !p->positions || p->positions>V8X_TILE) return false;
    unsigned fan[24]={0};
    for (unsigned i=0; i<p->count; ++i) {
        const struct v8x_batch *b=p->batches+i;
        if (b->expert>=24 || fan[b->expert] || !b->count || b->count>p->positions)
            return false;
        fan[b->expert]=b->count;
    }
    unsigned best=lr_choose(fan,lr_slots+p->layer);
    uint32_t lba;
    if (best>=24 || !lr_gate_source(p->layer,best,&lba)) return false;
    lr_wave=(__typeof__(lr_wave)){.layer=p->layer,.expert=best,.lba=lba,.active=true};
    return true;
}
"""

LOOKUP = """
bool lr_gate_source(unsigned layer, unsigned expert, uint32_t *lba)
{
    struct v8_band band;
    if (v8_lookup(layer,V8_GATE,expert,0,&band) || band.payload_in_sector ||
        band.rows!=64 || band.cols!=768 || band.format!=V8_Q4 ||
        band.valid_bytes!=28416u || band.padded_bytes!=28672u ||
        band.sector>480042u-56u)
        return false;
    *lba=16136448u+band.sector;
    return true;
}
"""


def check_cart(base):
    end = base + (LAYERS - 1) * STRIDE + BAND + 4
    if base % 2048 or not any(CART + lo <= base - 4 and end <= CART + hi for lo, hi in WINDOWS):
        raise ValueError("candidate guarded cart slots outside an aligned TBRF-control window")


def variant(unit, data, *, base):
    data = attention(unit, data)
    if unit.name == "tinybrain.c":
        marker = "            s->residual[i] += sum;\n        }\n    }\n    return 0;\n}"
        data = edit(data, marker, marker.replace("    return 0;", "    lr_finish_wave();\n    return 0;"))
        return "extern void lr_finish_wave(void);\n" + data + LOOKUP
    if unit.name != "native.c":
        return data
    marker = "static inline int v8_image_c_begin("
    text = f"#define LR_CART_BASE {base:#010x}u\nextern void *tbmd_packet(void);\n"
    text += (HERE / "live_resident_runtime.inc").read_text()
    data = edit(data, marker, text + "\n" + marker)
    data = edit(data, "rh.lo=v8c_peek", "lr_guards(c,false);\n    rh.lo=v8c_peek")
    data = edit(data, "if (head<0 ||", """if (head==0) head=lr_address(c,lba,sectors,ram,&source,&hit);
    if (head<0 ||""")
    data = edit(data, "if (head==1) rh_publish(hit,bytes);", """if (head==3) {
        lr_join(c);
        if (hit) ++lr_hits;
    }
    if (head==1) rh_publish(hit,bytes);""")
    data = edit(data, "if (!v8c_command(c,'i',0,0))",
                "lr_guards(c,true);\n        if (!v8c_command(c,'i',0,0))")
    data = edit(data, "if (!c || !c->active) return -1;\n    v8c_idle(c);",
                "if (!c || !c->active) return -1;\n    if (lr_wave.active) v8c_retain(c,178);\n    v8c_idle(c);")
    data = edit(data, "c->quiesced=true;",
                "c->quiesced=true;\n    if (!c->failure) for (unsigned i=0;i<LR_LAYERS;++i) lr_slots[i].ready=false;")
    data = edit(data, "c->stages+rh.hits+rq.hits", "c->stages+rh.hits+rq.hits+lr_hits")
    marker = "extern enum v8x_result __real_v8x_execute("
    data = edit(data, marker, BINDING + f"""
void lr_finish_wave(void)
{{
    if (!lr_wave.active) return;
    if (!{JOINED}) v8c_retain(&controller,179);
    lr_commit(&controller);
}}

""" + marker)
    data = edit(data, "enum v8x_result rc=__real_v8x_execute(p,live,grant,cb,ctx);", f"""
    if (!{JOINED}) v8c_retain(&controller,179);
    if (!lr_bind(p)) {{ v8c_fail(&controller,176); return V8X_READ; }}
    enum v8x_result rc=__real_v8x_execute(p,live,grant,cb,ctx);
    if (rc!=V8X_OK && lr_wave.requested) {{
        v8c_retain(&controller,178);
    }} else if (rc!=V8X_OK) {{
        lr_wave.active=false;
        v8c_fail(&controller,176);
    }}""")
    data = edit(data, "for (unsigned j=0;j<end;++j) report(j);",
                "for (unsigned j=0;j<end;++j) report(j);\n"
                '    debugf(TAG ",LIVE,fills=%u,hits=%u,replaced=%u\\n",lr_fills,lr_hits,lr_replaced);')
    return (data.replace("TBRQ,", "TBLC,").replace('"TBRQ"', '"TBLC"')
            .replace('"tbrq28"', '"tblc28"')
            .replace('"tinybrain_staged_resident_attention"', f'"{NAME}"'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("emit", "build"))
    parser.add_argument("--candidate-cart-base", type=lambda s: int(s, 0), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        check_cart(args.candidate_cart_base)
        if (args.action == "build") != bool(args.output) or (
            args.output and args.output.parent != Path("/Volumes/NVM/T64-build")
        ):
            raise ValueError("build requires a fresh --output directly under /Volumes/NVM/T64-build")
        configure("all")
        check_lookup()
        adapt = partial(variant, base=args.candidate_cart_base)
        native = build.HERE / "native.c"
        if args.action == "emit":
            sys.stdout.write(adapt(native, build.source(native)))
        else:
            build.MAC, build.NAME = str(args.output), NAME
            build.build(mixed=True, adapt=adapt)
    except (OSError, ValueError) as error:
        parser.exit(1, f"live resident: {error}\n")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
