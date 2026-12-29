"""ABBA comparison on one repeated mapped extent, using the staged guest controls."""
import argparse
import json
import sys

from staged_gate import dep, donor, extent, guest, HERE

dep.NAME = "tinybrain_staged_share"
dep.BUILD = "/Volumes/NVM/T64-build/tinybrain-staged-share-20261228"
dep.END = "TBLQ,NO_CART,issued=0"


def source(base, lba):
    first = guest(base, lba)
    prefix = first[:first.index("static unsigned origin,")]
    controls = first[first.index("static volatile unsigned failure"):first.index("static bool transfer_once")]
    return (prefix+"static unsigned origin, epoch;\n"+controls+
            (HERE/"staged_share.inc").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "ares"])
    if parser.parse_args().action == "ares":
        dep.ares(donor())
    else:
        r = json.load(sys.stdin)
        if r["status"] != "complete" or r["target"] != "/T64/TB28GATE.BIN":
            raise ValueError("wrong placement")
        lba = extent(json.dumps(r["mapping"]))
        if lba != 16135936:
            raise ValueError("mapping changed")
        dep.fixture = lambda base, host: source(base, lba)
        print("bound lba", lba, flush=True)
        dep.build(donor(), compute_only=True)
