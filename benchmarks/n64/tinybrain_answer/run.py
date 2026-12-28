"""Build the ROM on Mac or replay the native b18 answer in memory on Flux."""
import argparse
import inspect
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
CORE = N64 / "tinybrain"
CORE_REF = "e67a1307a3dd2cbfee856471a8c4acf5bedbedae"
MAC = "/Volumes/NVM/T64-build/tinybrain-answer-20261228"
UNITS = {
    "answer.o": HERE / "answer.c",
    "sd_reader.o": CORE / "sd_reader.c",
    "tinybrain.o": CORE / "tinybrain.c",
    "vocab.o": CORE / "vocab.c",
    "status.o": N64 / "common/t64_status.c",
    "sc64aux.o": N64 / "sc64aux.c",
    "crash_recovery.o": N64 / "crash_recovery.c",
}

sys.path.insert(0, str(CORE))
from active_experts import BLOB, MODEL, compile_probe
from build_stream import SDK, remote
from export_v8 import IMAGE_BYTES, VALUES, v8_image
from weight_mix import LAYOUTS, mixed_models
from weight_pair import Q4


def source(path):
    if path.parent == HERE:
        lines = path.read_text().splitlines()
    else:
        name = "benchmarks/n64/" + path.relative_to(N64).as_posix()
        lines = subprocess.check_output(
            ["git", "show", f"{CORE_REF}:{name}"], cwd=N64, text=True).splitlines()
    display = path.relative_to(N64).as_posix()
    out = [f'#line 1 "{display}"']
    for number, line in enumerate(lines, 1):
        match = re.fullmatch(r'#include "([^"]+)"', line)
        if match:
            candidates = (folder / match[1] for folder in (path.parent, CORE, N64))
            header = next((p for p in candidates if p.is_file()), None)
            if header is not None:
                out.extend((source(header), f'#line {number + 1} "{display}"'))
                continue
        out.append(line)
    return "\n".join(out) + "\n"


def build():
    def mac(*args, **kwargs):
        return remote(*args, directory=MAC, **kwargs)

    remote("mkdir", "-p", MAC + "/build", directory=str(Path(MAC).parent))
    mac("test", "!", "-e", "tinybrain_answer.z64")
    rules = (HERE / "Makefile").read_text()
    make = ["env", f"N64_INST={SDK}", f"TMPDIR={MAC}/build", "bash", "-ec",
            'gmake -f <(printf "%s\\n" "$1") "${@:2}"',
            "stream", rules, "CORE_DIR=core", "SDK_DIR=sdk"]
    met = {"answer.c", "core/sd_reader.c", "core/tinybrain.c", "core/vocab.c",
           "sdk/common/t64_status.c", "sdk/sc64aux.c", "sdk/crash_recovery.c"}
    make[-3] += "\n.PHONY: " + " ".join(sorted(met)) + "\n"
    plan = mac(*make, "-Bn", capture=True)
    built = set()
    for line in plan.splitlines():
        if " -c " not in line or " -o " not in line:
            continue
        cmd = shlex.split(line)
        if not cmd[0].endswith("mips64-elf-gcc"):
            continue
        obj = cmd[cmd.index("-o") + 1]
        unit = UNITS[Path(obj).name]
        i = cmd.index("-c") + 1
        cmd[i:i + 1] = ["-pipe", "-fstack-usage", "-x", "c", "-"]
        print(f"{unit.relative_to(N64)} -> {obj}", flush=True)
        mac("env", f"TMPDIR={MAC}/build", *cmd, data=source(unit))
        make.extend(("-o", obj))
        built.add(unit)
    if built != set(UNITS.values()):
        raise RuntimeError("incomplete compiler plan")
    mac(*make, "-B")
    mac("zhash", "tinybrain_answer.z64", "build/tinybrain_answer.elf")
    mac("wc", "-c", "tinybrain_answer.z64")


def host_replay(code):
    q4 = MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M"))
    exe = compile_probe(code, sanitize=True)
    try:
        with v8_image(q4, MODEL) as (image, fd):
            subprocess.run(["nice", "-n", "10", f"/proc/self/fd/{exe}", str(image)],
                           pass_fds=(exe, fd), check=True)
    finally:
        os.close(exe)


def host():
    code = ("#define _POSIX_C_SOURCE 200809L\n#define TB_V8\n" +
            source(UNITS["tinybrain.o"]) +
            "#define initialized vocab_initialized\n" +
            source(UNITS["vocab.o"]) +
            "#undef initialized\n" + source(UNITS["answer.o"]))
    body = ("import os,struct,subprocess,sys\nfrom pathlib import Path\n"
            "from contextlib import contextmanager\n"
            f"IMAGE_BYTES={IMAGE_BYTES}\nVALUES={VALUES!r}\n"
            f"MODEL=Path({str(MODEL)!r})\nBLOB={BLOB!r}\nQ4={Q4!r}\nLAYOUTS={LAYOUTS!r}\n"
            + "\n".join(inspect.getsource(f) for f in
                        (compile_probe, mixed_models, v8_image, host_replay))
            + f"\nhost_replay({code!r})\n")
    subprocess.run(["fleet-ssh", "flux", "/mnt/d/t64/lmeval-20261226/venv/bin/python", "-B", "-"],
                   input=body, text=True, check=True)

def ares():
    name = "benchmarks/n64/v6_k3_stripe/ares.sh"
    script = subprocess.check_output(
        ["git", "show", f"{CORE_REF}:{name}"], cwd=N64, text=True)
    script = (script.replace("/Volumes/NVM/T64-build/v6-k3-stripe-20261228", MAC)
              .replace("v6_k3_stripe", "tinybrain_answer")
              .replace("V6KV,END,", "TBA,END,")
              .replace("V6KV,FAIL,", "TBA,FAIL,")
              .replace("TBA,END,mode=fallback,cases=12,errors=0,restored=1",
                       "TBA,END,mode=unsupported,reason=mount,generated=0,positions=23")
              .replace("not in tail:", "not in tail or b'restored=1,ok=1' not in tail:"))
    subprocess.run(["bash", "-ec", script], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "host", "ares"))
    args = parser.parse_args()
    {"build": build, "host": host, "ares": ares}[args.action]()
