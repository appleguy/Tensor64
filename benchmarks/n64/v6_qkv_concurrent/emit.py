"""Derive the matched layer from the immutable V6QL fixture and Q4 source."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAYER = HERE.parent / "v6_qkv_layer"
spec = importlib.util.spec_from_file_location("layer_emit", LAYER/"emit.py")
layer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layer)

NAME = "v6_qkv_concurrent"
MAC_PIN = "v6-qkv-concurrent-20261228"
ARM_ORDER = "rccrcrrcrc"
LAYER_PIN = "1622d87e025211a4bf50241b1d3b33372bed335e"
once = layer.once
window = layer.window


def pinned_layer(name):
    return layer.pinned(LAYER_PIN, "v6_qkv_layer", name)


def q4():
    path = HERE.parents[3]/"codesign/l1-20261211/cycle-12b-20261212/specialists/v6-weight-c128-20261227/layout/affine/rsp_affine.S"
    stock = path.read_text()
    tile = stock[stock.index("affine_entry:"):]
    # The macros are already defined by the stock text.
    macros = window(tile, ".macro pair_products", "\n.balign 32")
    tile = once(tile, macros, "").replace("affine_", "raw_").replace("raw_entry:", "raw_tile:")
    tile = once(tile, "    break\n    nop", "    jr ra\n    nop")
    return stock + (HERE/"strip.S").read_text() + "\n" + tile


def compose(kind):
    if kind=="q4":
        return q4()
    for file in ("emit.py","oracle.h","reader.h","schedule.inc","layer.inc"):
        pinned_layer(file)
    src=layer.compose(kind)
    if kind=="rules":
        return src.replace(layer.NAME,NAME).replace("T64 V6 QKV Layer","T64 V6 Concurrent")
    if kind=="host":
        return src.replace("V6QL,","V6QC,")
    if kind!="guest":
        return src
    src=once(src,'    bool grouped,diagnostic,full;', '    bool grouped,diagnostic,full,concurrent;')
    src=once(src,'static void store_v(', 'static inline __attribute__((always_inline)) void store_v(')
    src=once(src,'static const char policies[]="frrfrffrfr";',f'static const char policies[]="{ARM_ORDER}";')
    src=once(src,'typedef struct {\n    unsigned qkv_end,',
             (HERE/"concurrent.inc").read_text()+'\ntypedef struct {\n    unsigned qkv_end,')
    src=once(src,'    run_qk(&state,0);','    start_raw(&state,0,NULL);\n    finish_raw(&state,0,NULL);')
    src=once(src,'    grouped_train(r);','    if (r->concurrent)\n        concurrent_train(r);\n    else\n        grouped_train(r);')
    src=once(src,'    rotate(q,D);\n    float *keys=',
             '    rotate(q,D);\n    if (r->diagnostic)\n        rotated_q_bad=float_bad(q,q_ref,D);\n    float *keys=')
    src=once(src,'const unsigned qkv_bad=float_bad','const unsigned qkv_bad=(r->diagnostic ? rotated_q_bad : 0)+float_bad')
    src=once(src,'    debugf("V6QL,CHECK,','    if (r->diagnostic && r->concurrent)\n        report_async(id);\n    debugf("V6QL,CHECK,')
    src=once(src,'    submit(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);\n    wait_sp(DMA_FLAGS,0);',
             '    ucode_lo=count();\n    submit(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);\n'
             '    wait_sp(DMA_FLAGS,0);\n    ucode_hi=count();')
    src=once(src,'    preflight();',
             '    debugf("V6QC,UCODE,lo=%u,hi=%u,bytes=%u\\n",ucode_lo,ucode_hi,(unsigned)(q4_end-q4_start));\n'
             '    preflight();')
    src=once(src,"        start_owned(&state,policies[id]=='f',id>=8,id>=8 ? 1 : id/4);",
             "        start_owned(&state,false,id>=8,id>=8 ? 1 : id/4);\n"
             "        state.concurrent=policies[id]=='c';")
    return src.replace("V6QL,","V6QC,").replace(layer.NAME,NAME).replace("v6ql28","v6qc28")


if __name__=="__main__":
    print(compose(sys.argv[1]),end="")
