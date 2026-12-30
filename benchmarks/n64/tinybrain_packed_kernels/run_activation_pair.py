"""Run the original AP host/ROM checks with only the AP .text input switched.

For a fresh execution set TB_AP_PAIR_BUILD to a new absolute Mac project
destination. Run host, build, linked, ares. Only the offline Ares fixture.
"""
import os
from pathlib import PurePosixPath
import sys
from unittest.mock import patch

import activation_pair
import run_activation as ap

PIN = "d4cbc40d5d910bcde34c97a88c1a3ff6a533c04eecff8b4ee95fcb16b4188db8"
ROOT = PurePosixPath("/Volumes/NVM/T64-build")
BUILD = PurePosixPath(os.environ.get("TB_AP_PAIR_BUILD", str(ROOT/"tinybrain-ap-pair-20261230/sched3")))
if ROOT not in BUILD.parents or ".." in BUILD.parts:
    raise ValueError("use a fresh ordinary Mac build directory")
ap.base.BUILD = str(BUILD)


def main(mode):
    if mode == "build":
        original = ap.runner.make_extra
        def assemble(target, text):
            if target != "activation" or text != (ap.HERE/"activation.S").read_text():
                raise ValueError("unexpected SDK input")
            original(target, activation_pair.microcode())
            ap.base.mac(str(BUILD), "python3", "-B", "-c",
                        "import subprocess; from pathlib import Path; p='obj/activation.bin'; "
                        "assert Path(p).stat().st_size==816 and "
                        "subprocess.check_output(['zhash',p],text=True).split()[0]==" + repr(PIN))
        ap.base.mac(str(BUILD.parent), "test", "!", "-e", str(BUILD/ap.base.ROM))
        with patch.object(ap.runner, "make_extra", assemble):
            ap.build(mode)
    else:
        if mode not in ("host","combined","linked","costs","ares"):
            raise ValueError(mode)
        ap.build(mode)


if __name__ == "__main__":
    main(sys.argv[1])
