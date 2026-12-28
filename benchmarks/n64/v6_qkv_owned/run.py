"""Reuse the accepted offline Mac build and Ares launcher with new paths."""
import subprocess
import sys

from emit import HERE, MAC_PIN, NAME, STRIPE_PIN, TRAIN_PIN, pinned

TRAIN = HERE.parent / "v6_qkv_train"


def launcher(kind):
    if kind=="link":
        src = pinned("ld.py",TRAIN,TRAIN_PIN)
        return src.replace(".text.run_case .text.sweep)",
                           ".text.run_case .text.sweep)\n"
                           "        obj/guest.o(.text.project_scheduled .text.project_groups_scheduled"
                           " .text.weight_invalidate .text.store_v.*)")
    if kind=="build":
        src = pinned("build.sh",TRAIN,TRAIN_PIN)
        return (src.replace('cd "$(dirname "$0")"', 'cd "$1"')
                .replace("v6-qkv-train-20261228", MAC_PIN)
                .replace("run 'python3 -B -' <ld.py", "python3 -B run.py link | run 'python3 -B -'")
                .replace("v6_qkv_train.z64", NAME + ".z64"))
    if kind=="ares":
        src = pinned("ares.sh", HERE.parent / "v6_k3_stripe", STRIPE_PIN)
        return (src.replace("v6-k3-stripe-20261228", MAC_PIN)
                .replace("v6_k3_stripe", NAME).replace("V6KV,", "V6QO,")
                .replace("fallback,cases=12", "fallback,cases=10")
                .replace("monotonic()+60", "monotonic()+140"))
    raise ValueError(kind)


if __name__=="__main__":
    kind = sys.argv[1]
    src = launcher(kind)
    if kind=="link":
        print(src,end="")
    else:
        subprocess.run(["bash","-ec",src,NAME,str(HERE)],check=True)
