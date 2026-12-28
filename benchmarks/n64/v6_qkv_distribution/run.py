"""Stream a new offline V6QD build, or run its own standalone Ares image."""
import subprocess
import sys
from emit import CASES,HERE,MAC_PIN,NAME,ctx,donor


def script(kind):
    src=donor("run").script(kind)
    if kind=="link":
        return src
    src=src.replace(ctx.MAC_PIN,MAC_PIN).replace(ctx.NAME,NAME)
    if kind=="ares":
        src=(src.replace("V6QX,","V6QD,").replace(f"fallback,cases={ctx.CASES}",f"fallback,cases={CASES}")
             .replace("monotonic()+600","monotonic()+900"))
    return src


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="link":
        print(script(cmd),end="")
    else:
        subprocess.run(["bash","-ec",script(cmd),NAME,str(HERE)],check=True)
