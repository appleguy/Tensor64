"""Offline build and Ares only. All generated translation units stream to the build host."""
import subprocess
import sys
from emit import CASES,HERE,MAC_PIN,NAME,layer,module,once


def script(kind):
    src=module("run",layer).script(kind)
    if kind=="link":
        return once(src,".text.reader_t*",".text.reader_t* .text.reader_live* .text.append_live* .text.softmax*")
    src=src.replace(layer.MAC_PIN,MAC_PIN).replace(layer.NAME,NAME)
    if kind=="build":
        # No guest assets are staged on the controlling host.
        return src
    if kind=="ares":
        return (src.replace("V6QL,","V6QX,").replace("fallback,cases=10",f"fallback,cases={CASES}")
                   .replace("monotonic()+200","monotonic()+600"))
    raise ValueError(kind)


if __name__=="__main__":
    kind=sys.argv[1]
    if kind=="link":
        print(script(kind),end="")
    else:
        subprocess.run(["bash","-ec",script(kind),NAME,str(HERE)],check=True)
