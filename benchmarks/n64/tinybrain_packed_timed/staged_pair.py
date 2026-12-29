"""Build the real two-band guest from two independent card placements."""
import argparse
import json
import subprocess

from staged_gate import BAND, HERE, dep, donor
from staged_share import source

dep.NAME = "tinybrain_staged_pair"
dep.BUILD = "/Volumes/NVM/T64-build/tinybrain-staged-pair-20261228"
dep.END = "TBLV,NO_CART,issued=0"
UP = "54e6b1f74c22166aac69bbf134442ee1a336d2fe401b1beec9593be5c90f41af"


def placement(kind, target, digest, sector):
    folder = "/Volumes/NVM/T64-build/tinybrain-"+kind+"-placement-20261228"
    r = json.loads(subprocess.check_output(["fleet-ssh", "-C", folder, "mac.local",
                                           "cat", "placement.json"]))
    m = r["mapping"]
    if (r["status"] != "complete" or r["target"] != "/T64/"+target or
            m["released"] is not True or m["sector"] != 0 or m["runs"] != [[sector, 56]] or
            m["bytes"] != 28672 or m["zhash"] != digest):
        raise ValueError("placement changed: "+target)
    print(target, m, flush=True)
    return m["runs"][0][0]


def fixture(base, host):
    gate = placement("band", "TB28GATE.BIN", BAND, 16135936)
    up = placement("up-band", "TB28UP.BIN", UP, 16136192)
    s = source(base, gate)
    words = json.loads(subprocess.check_output(
        ["fleet-ssh","-C","/mnt/d/t64/packed-v8-20261228","flux","python3","-B","-","up"],
        input=(HERE/"stage_oracle.py").read_bytes()))
    if len(words) != 64 or gate+56 > up:
        raise ValueError("invalid pair")
    preamble = (f'#define UP_LBA {up}u\n#define SHARE_USE 0\n#define TAG "TBLV"\n'
                '#define BUILD_ID "tblv28"\n#define TARGET "tinybrain_staged_pair"\n'
                'static const uint32_t up_bits[64]={'+
                ",".join(f"0x{int(w,16):08x}u" for w in words)+"};\n")
    # Share the same PI controls, SD init/release, interrupt masks and handback.
    controls = (s[:s.index("static bool prefill_swapped(")] +
                s[s.index("static bool cart_bounds("):s.index("static bool wait_head(")] +
                s[s.index("static void stop_list("):s.index("static bool consume(")])
    run = s[s.index("static unsigned run_all("):s.index("static void report(")]
    run = run[:run.index("    if (!bad && (!stage_sd")] + run[run.index("    setup=stamp();"):]
    main = s[s.index("int main(void)"):]
    main = main.replace("sectors=56,bytes=28416,rows=64", "sectors=112,bytes=56832,rows=128")
    main = main.replace("lba=%u,a=", "lba=%u,up=%u,a=").replace("BAND_LBA,CART,B,", "BAND_LBA,UP_LBA,CART,B,")
    return "#include <stdint.h>\n"+preamble+controls+(HERE/"staged_pair.inc").read_text()+"\n"+run+main


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "ares"])
    if parser.parse_args().action == "ares":
        dep.ares(donor())
    else:
        dep.fixture = fixture
        dep.build(donor(), compute_only=True)
