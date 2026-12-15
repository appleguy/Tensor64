"""Offline regression tests for the actual guest comparator, including stop cases.

A temporary host-only copy gets generated, non-model bytes. No SDK or ROM
is needed. With --built, also test the actual local image and its witness.
"""

import argparse
import functools
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
import tempfile
from pathlib import Path

import layout
import score_aperture as s
from layout import digest, validate


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("accepted invalid input")


def run(tmp, series, built):
    here = Path(__file__).resolve().parent
    q = here if built else tmp
    if built:
        rom = (q / "boundary.z64").read_bytes()
        assert rom == layout.image((q / "program.z64").read_bytes())
    else:
        # A synthetic in-process fixture. No valid boot program is generated.
        for f in ("main.c", "mock.h"):
            shutil.copyfile(here / f, tmp / f)
        bank = hashlib.shake_256(b"N64 PIT host v1").digest(64 * 416)
        layout.STIMULUS = s.STIMULUS = digest(bank)
        layout.emit(tmp, bank, series)
        media = bytearray(layout.SIZE)
        program = bytes.fromhex("80371240") + b"PIT,START,1,E3fix-ceea59df," + bank
        media[: len(program)] = program
        for j, page in enumerate(layout.PAGES):
            for offset in (0, 4096):
                start = (page << 17) + offset - 24
                media[start : start + 64] = bank[64 * j : 64 * (j + 1)]
        rom = bytes(media)
        (tmp / "boundary.z64").write_bytes(rom)
    verify = functools.partial(s.verify, series=series)

    def check(log, media, session=None):
        return s.check(log, media, series, session)

    b = Path(tmp) / "test"
    sp.run(
        [
            "clang",
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DPROBE_HOST",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "main.c",
            "-o",
            str(b),
        ],
        cwd=q,
        check=True,
    )
    good = {"none": 0, "low": 1, "high": 1, "multi": 6, "lead8": 32}
    bad = [
        "before",
        "after",
        "overflow",
        "cumulative",
        "timeout",
        "state",
        "elapsed",
        "restore",
        "profile",
    ]
    for mode in [*good, *bad]:
        z = sp.run(
            check=False,
            args=[str(b)],
            cwd=q,
            capture_output=True,
            text=True,
            env={**os.environ, "PIT_TEST": mode},
            timeout=30,
        )
        assert not z.stderr, (mode, z.stderr[:350])
        lines = z.stdout.splitlines()
        if mode in good:
            a = verify(lines, rom)
            assert (
                not z.returncode
                and a["bad_words"] == good[mode]
                and a["bytes"] == 212992 * 34
                and a["transfers"] == 212992
            ), (mode, a["bad_words"], a["bytes"])
            if mode == "none":
                clean = lines
            if mode == "multi":
                multi = lines
            if mode == "lead8":
                assert all(x[2] == 0 for row in a["rows"] for x in row["changes"])
        else:
            assert z.returncode == 1, mode
            reject(verify, lines, rom)
    s0 = ["EMU Ares, Vulkan ICDs disabled", "ROM_SHA256=" + digest(rom)]
    log = Path(tmp) / "capture"
    uid = "368c61c5-6fba-433b-b410-42027a63d980"

    def put(lines):
        log.write_text("\n".join(lines) + "\n")

    put(s0 + clean)
    assert check(log, q / "boundary.z64")["raw_clean"]
    reject(check, log, q / "boundary.z64", uid)
    put(["T64RUNNER,SESSION,id=" + uid, s0[1]] + multi)
    assert check(log, q / "boundary.z64", uid)["bad_words"] == 6
    reject(check, log, q / "boundary.z64")
    reject(check, log, q / "boundary.z64", uid.replace("0", "1"))
    put([s0[0], s0[1][:-1] + "?"] + clean)
    reject(check, log, q / "boundary.z64")
    cases = [
        clean[1:],
        clean[:-1],
        clean + clean[-1:],
        clean[:1] + clean[2:],
        clean[:1] + clean[1:],
        clean[:4] + clean[5:6] + clean[4:5] + clean[6:],
        clean + ["T64BENCH,CRASH"],
        multi[:2] + multi[3:],
        multi[:3] + multi[2:],
    ]
    cases[4] = clean[:3] + clean[2:]
    for a in cases:
        reject(verify, a, rom)
    count = 0
    for idx in [1, 2, -1]:
        for j in range(2, len(multi[idx].split(","))):
            row = multi[idx].split(",")
            if idx == 1 and j in (11, 12, 13, 14):
                continue
            r = multi.copy()
            x = row[j]
            row[j] = x[:-1] + ("1" if x[-1] != "1" else "2")
            r[idx] = ",".join(row)
            reject(verify, r, rom)
            count += 1
    for at in [0, 0x1FF000, (17 << 17) - 24, (432 << 17) + 4096 + 39, len(rom) - 1]:
        x = bytearray(rom)
        x[at] ^= 1
        reject(validate, x)
    report = {
        "host": True,
        "sanitized": True,
        "clean": len(clean),
        "dirty": good,
        "stops": bad,
        "mutated": count,
        "framing": len(cases),
        "bindings": 4,
        "layout": 5,
        "rom": digest(rom),
    }
    other = next(k for k in layout.SERIES if k != series)
    reject(s.verify, clean, rom, other)
    put([])
    reject(check, log, q / "boundary.z64")
    print(json.dumps(dict(report, series=series, built=built)))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run tests with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=layout.SERIES, default="aperture", nargs="?")
    parser.add_argument("--built", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tempdir:
        run(Path(tempdir), args.series, args.built)
