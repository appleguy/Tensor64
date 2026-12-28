"""Check the local word pair against original Diamond simulation primitives.

Pipe the installed models straight into the compiler. Only the synthetic
bench and counts live in this checkout. No license or project image is used.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

from .ledger import check
from .replay_score import records
from .word_pair import init_fields, pair_body

IMAGE = "sha256:7d8621a136c7a8ba142b60c85f166d04f0fee7e7f461366ae885b2059a240cd2"


def bench():
    words = [((i*0x78563413)^0xde19a54c)&0xffffffff for i in range(512)]
    # Same local memory declaration and lane wiring as the PAR transform.
    pair = pair_body()
    for bank in (0,1):
        marker = f"/* LOCAL_INIT_{bank} */"
        check(pair.count(marker)==1, "missing local primitive")
        pair = pair.replace(marker, init_fields(words,bank))
    return Path(__file__).with_name("word_vendor_tb.sv").read_text().replace("// INSERT_LOCAL_PAIR", pair)


def run(build):
    original = ('cd "$bindir"/../../cae_library/simulation/verilog/machxo2 && '
                'cat GSR.v PUR.v DP8KC.v PDPW8KC.v')
    device = shlex.join(["docker", "--host", "unix:///var/run/docker.sock", "run", "--rm",
                          "--network=none", "--pull=never", "--read-only", "--entrypoint", "/bin/bash",
                          IMAGE, "-lc", original])
    # Use the same native Icarus toolchain as the CPU tests.
    runner = ("set -e; export TMPDIR=$PWD; test ! -e vendor_test; "
              "trap 'rm -f vendor_test' EXIT; "
              "iverilog -g2012 -s tb_vendor -o vendor_test /dev/stdin && vvp vendor_test")
    source = bench().encode("ascii")
    with subprocess.Popen(["fleet-ssh","-C",str(build),"mac.local",runner],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as test:
        subprocess.run(["fleet-ssh","-C","/home/tech/T64-build","flux",device],
                       stdout=test.stdin, check=True)
        output = test.communicate(b"\n"+source)[0].decode()
        check(test.returncode==0, output[-500:])
    metrics, = records(output,"VENDOR","init_reads immediate adjacent sweep changed_bytes".split())
    check(tuple(metrics.values())==(512,8192,8192,8192,16384),"incomplete local test")
    return dict(metrics=metrics,model="Diamond 3.13 MachXO2 PDPW8KC and DP8KC",image=IMAGE)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build",type=Path)
    print(json.dumps(run(cli.parse_args().build), indent=2))
