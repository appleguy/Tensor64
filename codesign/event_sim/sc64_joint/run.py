"""Run the paired PI and SD study in a compiled Mac build. No source staging."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess


def matrix(variants=False, queues=False, windows=False):
    # Baseline 16-byte visits in both executables check the variant filter.
    if not (variants or queues):
        yield "pi64", "+MODE=1"
        yield "sd", "+MODE=2"
        yield "pi5", "+MODE=1 +LENGTH=5120"
    if windows:
        yield "both64", "+MODE=3"
        yield "both5", "+MODE=3 +LENGTH=5120"
        yield "shift", "+MODE=3 +PHASE=373"
        yield "same", "+MODE=3 +DEST=00800000"
        yield "offset", "+MODE=3 +DEST=02000200"
        yield "sdsame", "+MODE=2 +DEST=00800000"
        yield "sdoffset", "+MODE=2 +DEST=02000200"
        for width in (512, 4096):
            for mode in (1, 3):
                yield ("pi" if mode == 1 else "both") + f"_{width}b", f"+MODE={mode} +LENGTH={width}"
        for width in (512, 4096, 5120):
            yield f"short_phase_{width}", f"+MODE=3 +LENGTH={width} +PHASE=195"
            yield f"pi_short_phase_{width}", f"+MODE=1 +LENGTH={width} +PHASE=195"
        for phase in (1, 97, 195, 293, 489, 586, 684, 780):
            yield f"phase{phase}", f"+MODE=3 +PHASE={phase}"
            yield f"sdphase{phase}", f"+MODE=2 +PHASE={phase}"
        yield "sdphase373", "+MODE=2 +PHASE=373"
        for phase in (1, 97, 195, 293, 373, 489, 586, 684, 780):
            yield f"piphase{phase}", f"+MODE=1 +PHASE={phase}"
        for skew in (1, 31, 128, 399, 1031, 4321):
            yield f"skew{skew}", f"+MODE=3 +SKEW={skew}"
            yield f"piskew{skew}", f"+MODE=1 +SKEW={skew}"
        return
    for name, args in (("both64", ""), ("both5", "+LENGTH=5120"),
                       ("shift", "+PHASE=373"), ("same", "+DEST=00800000"),
                       ("offset", "+DEST=02000200")):
        yield name, "+MODE=3 " + args
        if queues:
            for label, flags in (("deep", "+DEEP"), ("soon", "+SOON"),
                                 ("reserve", "+RESERVE"),
                                 ("reserve_large", "+RESERVE +GROUP32"),
                                 ("deep_reserve_large", "+DEEP +RESERVE +GROUP32")):
                yield f"{label}_{name}", f"+MODE=3 {args} {flags}"
        elif variants:
            for label, flags in (("park", "+PARK"), ("large", "+GROUP32"),
                                 ("large_park", "+GROUP32 +PARK")):
                yield f"{label}_{name}", f"+MODE=3 {args} {flags}"


def read_log(log, completed="JOINT_OK"):
    # SMB can briefly expose a stale length with a zero-filled tail immediately
    # after the native writer exits. Read on that host before calling it a loss.
    text = log.read_text() if log.exists() else ""
    if "\x00" in text or not (completed in text or "%Error" in text):
        return subprocess.check_output(["fleet-ssh", "-C", str(log.parent), "mac.local",
                                        "cat " + shlex.quote(log.name)], text=True)
    return text


def run(build, case):
    name, args = case
    log = build / (name + ".log")
    if not log.exists():
        cmd = shlex.join(["./Vtb_chip", "+JOINT", "+DIGEST=/dev/null", *args.split()])
        subprocess.run(["fleet-ssh", "-C", str(build), "mac.local",
                        f"ulimit -c 0; set -C; {cmd} > {log.name} 2>&1"], check=False)
    text = read_log(log)
    print(name, "OK" if "JOINT_OK" in text else "FAILED",
          *[line for line in text.splitlines() if line.startswith(("SLICE,", "SD,", "PI,"))],
          sep="  ", flush=True)
    return "JOINT_OK" in text


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("--variants", action="store_true")
    p.add_argument("--queues", action="store_true")
    p.add_argument("--windows", action="store_true")
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    cases = dict(matrix(args.variants, args.queues, args.windows))
    tasks = [(n, cases[n]) for n in (args.only or cases)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda case: run(args.build.resolve(), case), tasks))
    raise SystemExit(0 if all(results) else 1)
