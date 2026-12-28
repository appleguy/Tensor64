"""Build or exercise the distinct Mac pin using the V6QL job entry points."""
import subprocess
import sys

from emit import HERE, MAC_PIN, NAME, layer, once, pinned_layer


def script(kind):
    donor = {}
    source = once(pinned_layer("run.py"),
                  "from emit import HERE, MAC_PIN, NAME, STRIPE, TRAIN, pinned",
                  "from layer_emit import HERE, MAC_PIN, NAME, STRIPE, TRAIN, pinned")
    sys.modules["layer_emit"]=layer
    exec(source,donor)
    source=donor["script"](kind)
    if kind=="link":
        return once(source,".text.append_rounded* .text.prepare_from* .text.rotate*",
                    ".text.append_rounded* .text.prepare_from* .text.rotate*"
                    " .text.start_raw .text.finish_raw .text.concurrent_train .text.softmax*")
    source=source.replace(layer.MAC_PIN, MAC_PIN).replace(layer.NAME, NAME).replace("V6QL,","V6QC,")
    if kind=="build":
        source=once(source,'build q4 <"$layout/affine/rsp_affine.S"', "python3 -B emit.py q4 | build q4")
        source=once(source,
                    "run 'cmp obj/q4.bin /Volumes/NVM/T64-build/v6-k3-color-20261228/obj/q4.bin'",
                    "run \"python3 -B -c 'from pathlib import Path; p=Path; b=p(\\\"obj/q4.bin\\\").read_bytes();"
                    " assert 512 < len(b) <= 4096 and b.startswith(p(\\\"../v6-qkv-layer-20261228/obj/q4.bin\\\").read_bytes())'\"")
    return source


if __name__=="__main__":
    kind=sys.argv[1]
    if kind=="link":
        print(script(kind),end="")
    else:
        subprocess.run(["bash","-ec",script(kind),NAME,str(HERE)],check=True)
