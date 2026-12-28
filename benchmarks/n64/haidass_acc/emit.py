"""Emit the scoped Haidass guest and exact checked ACC words to stdin."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONTROL = REPO.parent / ("codesign/l1-20261211/cycle-12b-20261212/specialists/"
     "image-c-sd-overlap-20261226/console-cycle-20261227/search/haidass/"
     "prefill/reuse/checkpoints/turn/optimizer")
PI = "c75fc05de2c858acd420861f878965d1772845d2"


def sdk(name):
    donor = HERE.parent / "v6_consumer_pi/emit.py"
    if subprocess.check_output(["git","cat-file","blob",
        f"{PI}:benchmarks/n64/v6_consumer_pi/emit.py"],cwd=HERE) != donor.read_bytes():
        raise ValueError("changed PI support pin")
    return subprocess.check_output([sys.executable,"-B",str(donor),name],
        text=True,cwd=HERE).replace("V6P,IMAGE,","HAC,IMAGE,")


def core(arm):
    sys.path[:0] = [str(CONTROL),str(REPO)]
    import optimizer as op
    k = op.k
    k.WEIGHT=(0x220,0x620)
    k.ACT,k.OUT,k.SUM,k.CONST,k.SCALE,k.PARAM=0xA20,0xC20,0xE20,0xFC0,0xFD0,0xFF0
    _,words,_ = op.compact({"control":op.BASE,"peeled":op.peeled}[arm],0)
    expected = 1080 if arm=="control" else 1324
    if len(words)*4!=expected or words[-1]!=13:
        raise ValueError("checked word shape")
    return words[:-1]


def generate(name):
    if name.startswith("sdk/"):
        return sdk(name)
    if name in ("control","peeled"):
        src=(HERE/"rsp_command.S").read_text()
        return src+"\n"+"".join(f"    .word 0x{v:08x}\n" for v in core(name))+"    jr ra\n    nop\n    .balign 8\n"
    if name in ("host","guest"):
        def expand(match):
            file=match.group(1)
            if file=="fixture.h":
                return (HERE/file).read_text().replace("#pragma once","")
            return sdk(file)
        return re.sub('^#include "([^"]+)"$',expand,(HERE/(name+".c")).read_text(),flags=re.M)
    if name=="embed":
        return ".section .rodata\n"+"".join(
            f'.balign 16\n.globl {tag}_start,{tag}_end\n{tag}_start:\n.incbin "obj/{tag}.bin"\n{tag}_end:\n'
            for tag in ("control","peeled"))
    raise ValueError(name)


if __name__=="__main__":
    sys.stdout.write(generate(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.58
