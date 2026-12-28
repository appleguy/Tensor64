"""Derive an isolated Mac build and emulator run from the existing launch text."""
import subprocess
import sys

from emit import HERE, MAC_PIN, NAME, STRIPE, TRAIN, pinned


def script(kind):
    if kind=="link":
        src=pinned(TRAIN,"v6_qkv_train","ld.py")
        # The exact-scale fallback stays linked but L3 uses only normal scale
        # trailers. Give the active rotary/attention/prepare code its indices.
        src=src.replace(".text.reduce4 .text.reduce_exact", ".text.reduce4")
        return src.replace(".text.run_case .text.sweep)",
                           ".text.run_case .text.sweep)\n"
                           "        obj/guest.o(.text.project_scheduled .text.project_groups_scheduled"
                           " .text.weight_invalidate .text.store_v.* .text.next_output .text.output_progress"
                           " .text.run_o .text.reader_t* .text.paired_qk* .text.paired_av*"
                           " .text.append_rounded* .text.prepare_from* .text.rotate*)")
    if kind=="build":
        src=pinned(TRAIN,"v6_qkv_train","build.sh")
        return (src.replace('cd "$(dirname "$0")"','cd "$1"')
                .replace("v6-qkv-train-20261228", MAC_PIN)
                .replace("run 'python3 -B -' <ld.py", "python3 -B run.py link | run 'python3 -B -'")
                .replace("v6_qkv_train.z64",NAME+".z64"))
    if kind=="ares":
        src=pinned(STRIPE,"v6_k3_stripe","ares.sh")
        return (src.replace("v6-k3-stripe-20261228",MAC_PIN).replace("v6_k3_stripe",NAME)
                .replace("V6KV,","V6QL,").replace("fallback,cases=12","fallback,cases=10")
                .replace("monotonic()+60","monotonic()+200"))
    raise ValueError(kind)


if __name__=="__main__":
    kind=sys.argv[1]
    if kind=="link":
        print(script(kind),end="")
    else:
        subprocess.run(["bash","-ec",script(kind),NAME,str(HERE)],check=True)
