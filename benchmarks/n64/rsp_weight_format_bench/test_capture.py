#!/usr/bin/env python3
"""Host-only raw capture validation; never opens SC64 or Ares."""
import io
import subprocess
import sys

import run_physical as runner

VARIANTS = ["w16", "w8_lpv", "w8_luv", "w4_serial", "w4_grouped",
            "w4_swpipe", "w4_dualfill", "w2_xd", "w4_xd", "w3_vcc",
            "t_vcc", "w4_bat", "t5_bat", "w4_cmp", "w4_bfp"]


def fixture(legacy=True):
    rows = []
    for marker, count in runner.EXPECTED.items():
        for i in range(count):
            if marker == "KERNEL":
                v = VARIANTS[i]
                err = int(legacy and v in runner.KNOWN_INEXACT)
                rows.append(f"T64BENCH,KERNEL,variant={v},max_err={err}.0,errors={err}")
            elif marker == "TILEOVERLAP":
                mode, d, reps = sorted(runner.TILE_CASES)[i]
                rows.append(f"T64BENCH,TILEOVERLAP,mode={mode},d={d},rows=8,context=64,"
                            f"slabs_per_tile={d//128},rsp_reps={reps},max_err=0.0,errors=0")
            elif marker == "END":
                n = len(runner.KNOWN_INEXACT) if legacy else 0
                rows.append(f"T64BENCH,END,errors={n},pass={int(n == 0)}")
            elif marker in ("PI", "DEQUANT"):
                rows.append(f"T64BENCH,{marker},errors=0")
            else:
                rows.append(f"T64BENCH,{marker},index={i}")
    return rows


def run(rows, expect_failure=False):
    # One bulk write deliberately tests piped stdout, not per-line sleeps.
    code = "import sys;sys.stdout.write(" + repr("\n".join(rows) + "\n") + ");sys.stdout.flush()"
    child = subprocess.Popen([sys.executable, "-u", "-c", code],
                             stdout=subprocess.PIPE, text=True)
    try:
        try:
            got = runner.capture_lines(child, io.StringIO(), 1.5)
        except RuntimeError:
            assert expect_failure
        else:
            assert not expect_failure and got == runner.EXPECTED
    finally:
        child.wait(timeout=5)


def main():
    run(fixture(True))
    run(fixture(False))
    bad = fixture(True)
    bad[next(i for i, r in enumerate(bad) if "TILEOVERLAP" in r)] = (
        "T64BENCH,TILEOVERLAP,mode=striped,max_err=1.0,errors=1")
    run(bad, True)
    bad = fixture(True)
    bad.pop(next(i for i, r in enumerate(bad) if "TILEOVERLAP" in r))
    run(bad, True)
    bad = fixture(True)
    first = next(i for i, r in enumerate(bad) if "TILEOVERLAP" in r)
    bad[first] = bad[first + 1]  # 12 rows, but duplicate schedule/width/reps case
    run(bad, True)
    bad = fixture(True)
    bad[-1] = "T64BENCH,END,errors=5,pass=0"
    run(bad, True)
    bad = fixture(True)
    bad[next(i for i, r in enumerate(bad) if "variant=w16" in r)] = (
        "T64BENCH,KERNEL,variant=w16,max_err=1.0,errors=1")
    run(bad, True)
    bad = fixture(True)
    bad.insert(1, "T64BENCH,TIMEOUT,phase=tile_overlap")
    run(bad, True)
    print("test_capture ok: legacy-only, all-exact, overlap/error/timeout/cardinality guards")


if __name__ == "__main__":
    main()
