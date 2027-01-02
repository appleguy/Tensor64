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

RSPL = Path(os.environ.get("T64_RSPL", "/Volumes/sNVM/Research/rspl/src")).resolve()
EVIDENCE = Path(os.environ.get("T64_RSPL_OUTPUT", "/Volumes/sNVM/workspaces/Tensor64/work/kernel-library/rspl"))
REMOTE = "/Volumes/NVM/agent-work/t64-rspl"


def compile_rs(source, name, reorder=False, seed=1):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    output = EVIDENCE / f"{name}.S"
    flags = ["--reorder", f"--opt-seed={seed}", "--opt-iters=2000", "--opt-time=4", "--opt-workers=1"] if reorder else []
    cmd = ["node", "--import", str(HERE / "resolve.mjs"), "src/cli.js", str(source),
           "--no-rspq-wrapper", "-o", str(output), *flags]
    result = subprocess.run(cmd, cwd=RSPL, capture_output=True, text=True)
    (EVIDENCE / f"{name}.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    return output.read_text()


def instructions(text, name):
    """Translate operand spelling from the bare RSPL output to rsp.inc syntax."""
    start = next(i for i, line in enumerate(text.splitlines()) if line.startswith(name + ":"))
    lines = []
    for raw in text.splitlines()[start + 1:]:
        line = raw.split("##", 1)[0].strip()
        if not line:
            continue
        line = re.sub(r"\$(zero|at|gp|sp|fp|ra|[astkv]\d)\b", r"\1", line)
        line = re.sub(r"(\$v\d\d)\.v\b", r"\1", line)
        if line == "addiu t3, t3, 65535":
            line = "addiu t3, t3, -1"
        lines.append(line)
    return lines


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
