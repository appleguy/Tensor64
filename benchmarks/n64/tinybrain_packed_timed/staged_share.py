"""ABBA comparison on one repeated mapped extent, using the staged guest controls."""
import argparse
import json
import sys

from staged_gate import dep, donor, extent, guest, HERE

dep.NAME = "tinybrain_staged_share"
dep.BUILD = "/Volumes/NVM/T64-build/tinybrain-staged-share-20261228"
dep.END = "TBLQ,NO_CART,issued=0"


def source(base, lba, consumer=False):
    first = guest(base, lba)
    prefix = first[:first.index("static unsigned origin,")]
    controls = first[first.index("static volatile unsigned failure"):first.index("static bool transfer_once")]
    select = ('#define SHARE_USE 1\n#define TAG "TBLU"\n#define BUILD_ID "tblu28"\n'
              '#define TARGET "tinybrain_staged_use"\n') if consumer else ""
    return (prefix+"static unsigned origin, epoch;\n"+controls+select+
            (HERE/"staged_share.inc").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "ares"])
    parser.add_argument("--consumer", action="store_true")
    args = parser.parse_args()
    if args.consumer:
        dep.NAME = "tinybrain_staged_use"
        dep.BUILD = "/Volumes/NVM/T64-build/tinybrain-staged-use-20261228"
        dep.END = "TBLU,NO_CART,issued=0"
    if args.action == "ares":
        dep.ares(donor())
    else:
        r = json.load(sys.stdin)
        if r["status"] != "complete" or r["target"] != "/T64/TB28GATE.BIN":
            raise ValueError("wrong placement")
        lba = extent(json.dumps(r["mapping"]))
        if lba != 16135936:
            raise ValueError("mapping changed")
        dep.fixture = lambda base, host: source(base, lba, args.consumer)
        print("bound lba", lba, flush=True)
        dep.build(donor(), compute_only=True)
