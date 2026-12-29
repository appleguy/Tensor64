"""Stream build inputs to the Mac and use an independent emulator pin."""
import subprocess
import sys
from emit import HERE, SPLIT, NAME, MAC, PIN, pinned, once


def script(kind):
    if kind == "build":
        src = pinned(SPLIT, PIN, "build.sh")
        src = once(src, 'cd "$(dirname "$0")"', 'cd "$1"')
        return src.replace("v6-split-checkpoint-20261228", MAC).replace(SPLIT, NAME)
    if kind == "ares":
        src = pinned("v6_k3_stripe", "564ca1be8137cbfff45ded8b2fff6630307f23b5", "ares.sh")
        return (src.replace("v6-k3-stripe-20261228", MAC).replace("v6_k3_stripe", NAME)
                .replace("V6KV", "V6GP").replace("fallback,cases=12", "boot,cases=10"))
    raise ValueError(kind)


if __name__ == "__main__":
    subprocess.run(["bash", "-ec", script(sys.argv[1]), NAME, str(HERE)], check=True)
