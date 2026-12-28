"""Reuse the accepted offline build, link and Ares launcher without modifying donors."""
from pathlib import Path
import subprocess
import sys

from emit import HERE, NAME, TRAIN, pinned, TRAIN_PIN

PIN = "v6-qkv-train-scheduled-20261228"


def launcher(kind):
    if kind == "link":
        src = pinned(TRAIN, TRAIN_PIN, "ld.py")
        return src.replace(".text.run_case .text.sweep)",
                           ".text.run_case .text.sweep)\n"
                           "        obj/guest.o(.text.project_scheduled .text.project_stripe_scheduled "
                           ".text.project_groups_scheduled .text.store_v.*)")
    if kind == "build":
        text = pinned(TRAIN, TRAIN_PIN, "build.sh")
        return (text.replace('cd "$(dirname "$0")"', 'cd "$1"')
                .replace("v6-qkv-train-20261228", PIN)
                .replace("run 'python3 -B -' <ld.py", "python3 -B run.py link | run 'python3 -B -'")
                .replace("v6_qkv_train.z64", NAME + ".z64"))
    if kind == "ares":
        donor = HERE.parent / "v6_k3_stripe"
        text = pinned(donor, "564ca1be8137cbfff45ded8b2fff6630307f23b5", "ares.sh")
        return (text.replace("v6-k3-stripe-20261228", PIN)
                .replace("v6_k3_stripe", NAME).replace("V6KV,", "V6QTS,")
                .replace("fallback,cases=12", "fallback,cases=20")
                .replace("monotonic()+60", "monotonic()+150"))
    raise ValueError(kind)


if __name__ == "__main__":
    kind = sys.argv[1]
    src = launcher(kind)
    if kind == "link":
        print(src, end="")
    else:
        subprocess.run(["bash", "-ec", src, NAME, str(HERE)], check=True)
