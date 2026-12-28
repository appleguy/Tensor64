"""Link a distinct exact strip reducer against the immutable concurrent guest."""
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
DONOR=HERE.parent/"v6_qkv_concurrent"
SPEC=importlib.util.spec_from_file_location("concurrent_emit",DONOR/"emit.py")
donor=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(donor)
PIN="ef1fd6799102b4a78a92b5ac3e26479ea2226ce0"
NAME="v6_qkv_reduce"
MAC_PIN="v6-qkv-reduce-20261228"
ARMS="crrcrccrcr"
once=donor.once
window=donor.window


def pinned(name):
    return donor.layer.pinned(PIN,DONOR.name,name)


def local(name):
    return '\n#line 1 "'+name+'"\n'+(HERE/name).read_text()+"\n"


def compose(kind):
    for name in ("emit.py","concurrent.inc","strip.S"):
        pinned(name)
    src=donor.compose(kind)
    if kind=="rules":
        return src.replace(donor.NAME,NAME).replace("T64 V6 Concurrent","T64 V6 Reduce")
    if kind not in ("host","guest"):
        return src
    src=src.replace("V6QC,","V6QR,").replace(donor.NAME,NAME).replace("v6qc28","v6qr28")
    if kind=="host":
        return host(src)
    src=once(src,'bool grouped,diagnostic,full,concurrent;','bool grouped,diagnostic,full,concurrent,special_reduce;')
    src=once(src,donor.ARM_ORDER,ARMS)
    src=once(src,'enum { RAW_PC=0x200,',local("reduce.inc")+'\nenum { RAW_PC=0x200,')
    old=window(src,'    for (unsigned tile=0;tile<RAW_TILES;++tile) {','    r->qk|=1u<<band;')
    src=once(src,old,
             '    if (r->special_reduce && selective_scale && !exact_tiles) {\n'
             '        reduce_normal_strip(actual,returned,live_q4,alpha);\n'
             '    } else {\n'+''.join('    '+line for line in old.splitlines(keepends=True))+'    }\n')
    src=once(src,'    start_raw(&state,0,NULL);','    state.special_reduce=true;\n    start_raw(&state,0,NULL);')
    src=once(src,"        state.concurrent=policies[id]=='c';",
             "        state.concurrent=true;\n        state.special_reduce=policies[id]=='r';")
    # Certify the actual synthetic source before any cases; this census is
    # independent of the selected arm and is never charged in the paired wall.
    src=once(src,'    oracle_layer();\n    k_fixture(p,0);',
             '    oracle_layer();\n    for (unsigned b=0;b<N_QK;++b) {\n'
             '        k_fixture(p,b);\n        if (!normal_metadata(packed.q4))\n'
             '            fail("qk_scale_census");\n    }\n    k_fixture(p,0);')
    return src


def host(src):
    src=once(src,'static int host_layer(void)',local("reduce.inc")+local("host.inc")+'\nstatic int host_layer(void)')
    return once(src,'    if (host_layer()) return 9;', '    if (host_strip() || host_layer()) return 9;')


if __name__=="__main__":
    print(compose(sys.argv[1]),end="")
