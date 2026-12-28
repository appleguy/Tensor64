"""Generate the activation/PI probe from accepted V6B/V6X arithmetic."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_signed_pi"
PIN = "8d8e8ed7bf0f2035a8962accdb93e2c2bdf4f537"


def local(file):
    return (HERE / file).read_text()


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one donor span: {old}")
    return source.replace(old, new)


def donor(target):
    for file in ("emit.py", "guest.inc", "plan.h", "host.inc"):
        pinned = subprocess.check_output(
            ["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/v6_signed_pi/{file}"],
            cwd=HERE,text=True)
        if (DONOR / file).read_text() != pinned:
            raise ValueError(f"changed signed donor: {file}")
    return subprocess.check_output([sys.executable,"-B","emit.py",target],cwd=DONOR,text=True)


def guest():
    source = donor("guest")
    prefix = source[:source.index("static void reference(shape p)")]
    # Timed preparation remains the donor implementation. The new test owns
    # all setup, guards and raw endpoint instrumentation outside that function.
    prefix = prefix[:prefix.index("static _Alignas(16) slot returned[MAX_TILES];")] + """
static float inputs[MAX_SLABS][K], alpha[MAX_SLABS];
""" + prefix[prefix.index("static unsigned tile_rows(shape p)"):]
    for old,new in (
        ("static _Alignas(16) act4 acts4[MAX_SLABS];",
         "static struct { _Alignas(16) uint8_t pre[64]; act4 body[MAX_SLABS]; uint8_t post[64]; } a4;\n#define acts4 a4.body"),
        ("static _Alignas(16) act6 acts6[MAX_SLABS];",
         "static struct { _Alignas(16) uint8_t pre[64]; act6 body[MAX_SLABS]; uint8_t post[64]; } a6;\n#define acts6 a6.body"),
        ("static void prepare(shape p)", "static __attribute__((noinline,noclone)) void prepare(shape p)"),
    ):
        prefix = replace(prefix,old,new)
    start = prefix.index("/* Independent positive/negative binary16 decode")
    prefix = prefix[:start] + prefix[prefix.index("static uint16_t minimum(",start):]
    prefix = replace(prefix,"static int signed_byte(unsigned u) { return (int)u - (u >= 128 ? 256 : 0); }\n","")
    support = source[source.index("#define count_read count"):source.index("/* Inserted before the .24.10 wrapper.")]
    count = source[source.index("static inline unsigned count(void)"):source.index("static __attribute__((noinline)) void wait_slow")]
    scaffold = source[source.index("static pipe_profile profile;"):source.index("static bool reserve_destination(void)")]
    scaffold = replace(scaffold, "static volatile uint8_t *pi_destination;\nstatic uint8_t expected_packet[CAPACITY];\n", "")
    return (prefix+"\n#include <libdragon.h>\n#include <rsp.h>\n"+count+
            (support+scaffold).replace("V6X,","V6AD,")+local("prep.inc")+local("guest.inc"))


def host():
    return (replace(donor("host"),"int main(int argc, char **argv)",
                    "static int donor_main(int argc, char **argv)")+
            local("prep.inc")+local("host.inc"))


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "guest":
        output = guest()
    elif name == "host":
        output = host()
    elif name == "rules":
        output = donor(name).replace("v6_signed_pi","v6_activation_carry").replace(
            "T64 V6 Signed PI","T64 V6 Activation Carry").replace("obj/embed.o ","")
    else:
        output = donor(name)
    print(output)
