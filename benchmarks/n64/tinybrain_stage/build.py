"""Use the pinned inventory build route with a distinct streamed guest and pin."""
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
N64=HERE.parent
PIN="/Volumes/NVM/T64-build/tinybrain-stage-20261228"
ROM="tinybrain_stage.z64"
SDK="/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"
DONOR="f8fc23e78fcdcc7fdcb4f8e821d968d8b6d22d71"


def pinned(rev,path):
    return subprocess.check_output(["git","show",f"{rev}:{path}"],cwd=HERE,text=True)


def build():
    source=pinned(DONOR,"benchmarks/n64/tinybrain_inventory/build.py")
    scope={"__name__":"stage_build","__file__":__file__}
    exec(source,scope)
    units=scope["UNITS"]
    del units["inventory"]
    scope.update(PIN=PIN,ROM=ROM)
    source=scope["source"]
    if sys.argv[1]=="host":
        subprocess.run(["fleet-ssh","-C","/Volumes/NVM/T64-build","mac.local",
                        "mkdir","-p",f"{PIN}/obj"],check=True)
        scope["make"]("host",content=source(HERE/"test_stage.c"))
    elif sys.argv[1]=="rom":
        scope["run"]()
    else:
        raise ValueError(sys.argv[1])


if __name__=="__main__":
    build()
