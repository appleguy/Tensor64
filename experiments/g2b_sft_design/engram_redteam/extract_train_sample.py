#!/usr/bin/env python3
"""Stream 4096 reproducibly sampled original P2 TRAIN token documents to stdout.

Execute on the host holding read-only general.sqlite; pipe bytes to Mac.
NO training/GPU calls, and no writes to the source SQLite or its directory.
"""
import argparse
import random
import sqlite3
import struct
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", default="/srv/wNVM/datasets/tensor64/from-E-20261116/g2b-prod-frozen/p2/general.sqlite")
    parser.add_argument("--total-docs", type=int, default=789952)
    parser.add_argument("--sample-docs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1996)
    a = parser.parse_args()
    if a.sample_docs < 1 or a.sample_docs > a.total_docs:
        raise ValueError("sample-docs must be within the known full corpus")
    db = sqlite3.connect("file:" + a.sqlite + "?mode=ro", uri=True)
    out = sys.stdout.buffer
    for ordinal in random.Random(a.seed).sample(range(a.total_docs), a.sample_docs):
        row = db.execute("SELECT tokens FROM documents WHERE ordinal=?", (ordinal,)).fetchone()
        if not row:
            raise RuntimeError("missing tokenized document: " + str(ordinal))
        buf = bytes(row[0])
        if not buf or len(buf) % 2:
            raise ValueError("invalid uint16 document")
        out.write(struct.pack("<I", len(buf) // 2))
        out.write(buf)
    db.close()


if __name__ == "__main__":
    main()
