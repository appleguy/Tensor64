"""Build/run an independent Mac pin using the concurrent guest's job scripts."""
import subprocess
import sys

from emit import HERE, MAC_PIN, NAME, donor, once, pinned


def script(kind):
    scope={}
    source=once(pinned("run.py"),"from emit import HERE, MAC_PIN, NAME, layer, once, pinned_layer",
                "from concurrent_emit import HERE, MAC_PIN, NAME, layer, once, pinned_layer")
    sys.modules["concurrent_emit"]=donor
    exec(source,scope)
    text=scope["script"](kind).replace(donor.MAC_PIN,MAC_PIN).replace(donor.NAME,NAME).replace("V6QC,","V6QR,")
    if kind=="link":
        return once(text,".text.concurrent_train .text.softmax*)",
                    ".text.concurrent_train .text.softmax*)\n"
                    "        . = ALIGN(0x4000) + 0xc40;\n"
                    "        obj/guest.o(.text.reduce_normal_strip*)")
    return text


if __name__=="__main__":
    kind=sys.argv[1]
    if kind=="link":
        print(script(kind),end="")
    else:
        subprocess.run(["bash","-ec",script(kind),NAME,str(HERE)],check=True)
