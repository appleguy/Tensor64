"""Compile RSPL and use the library's event runner with lane-owned scratch paths."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import event_run
import record
import guard

RSPL = Path(os.environ.get("T64_RSPL", "/Volumes/sNVM/Research/rspl/src")).resolve()
EVIDENCE = Path(os.environ.get("T64_RSPL_OUTPUT", "/Volumes/sNVM/workspaces/Tensor64/work/kernel-library/rspl"))
REMOTE = os.environ.get("T64_RSPL_REMOTE", "/Volumes/NVM/agent-work/kernel-rspl")


def compile_rs(source, name, reorder=False, seed=1, folder=EVIDENCE):
    preflight(source)
    folder.mkdir(parents=True, exist_ok=True)
    output = (folder / f"{name}.S").resolve()
    flags = ["--reorder", f"--opt-seed={seed}", "--opt-iters=2000", "--opt-time=4", "--opt-workers=1"] if reorder else []
    cmd = ["node", "--import", str(HERE / "resolve.mjs"), "src/cli.js", str(Path(source).resolve()),
           "--no-rspq-wrapper", "-o", str(output), *flags]
    result = subprocess.run(cmd, cwd=RSPL, capture_output=True, text=True)
    (folder / f"{name}.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    return output.read_text()


def preflight(source):
    """Check compiler-expanded code before even the normal delay-slot fill."""
    cmd = ["node", "--import", str(HERE / "resolve.mjs"), str(HERE / "preflight.mjs"),
           str(Path(source).resolve())]
    result = subprocess.run(cmd, cwd=RSPL, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    guard.check(result.stdout)


def normalize(text):
    """Translate operand spelling from the bare RSPL output to rsp.inc syntax."""
    for raw in text.splitlines():
        line = raw.split("##", 1)[0].strip()
        if line:
            line = re.sub(r"\$(zero|at|gp|sp|fp|ra|[astkv]\d|v[01])\b", r"\1", line)
            line = re.sub(r"(\$v\d\d)\.v\b", r"\1", line)
            immediate = re.fullmatch(r"(addiu\s+[^,]+,\s*[^,]+,\s*)(\d+)", line)
            if immediate and 32768 <= int(immediate[2]) <= 65535:
                line = immediate[1] + str(int(immediate[2]) - 65536)
            yield line


def instructions(text, name):
    lines = list(normalize(text))
    return lines[lines.index(name + ":") + 1:]


def assemble(source):
    toolchain = record.TOOLS
    path = REMOTE + "/assemble"
    flags = f"-march=mips1 -mabi=32 -Wa,--fatal-warnings -nostartfiles -nostdlib -I{toolchain}/mips64-elf/include"
    script = (f"mkdir -p {shlex.quote(path)} && cd {shlex.quote(path)} && cat > kernel.S && "
              f"{toolchain}/bin/mips64-elf-gcc {flags} -c kernel.S -o kernel.o && "
              f"{toolchain}/bin/mips64-elf-objcopy -O binary -j .text kernel.o kernel.bin && cat kernel.bin")
    done = subprocess.run(["fleet-ssh", event_run.HOST, script], input=source.encode(), capture_output=True)
    if done.returncode or not done.stdout:
        raise RuntimeError(done.stderr.decode())
    return done.stdout


def run(jobs):
    event_run.SCRATCH = REMOTE + "/kernel-run.tape"
    return event_run.run(jobs)
