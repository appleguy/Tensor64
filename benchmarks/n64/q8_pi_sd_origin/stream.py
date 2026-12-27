"""Select a framebuffer location over the accepted q8vi27 compiler stream."""
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REV = "ffe29f0dcb81737a9879dc8eaafae3be4cd0b464"
VI = "benchmarks/n64/q8_pi_sd_vi"
FLAVOR = os.environ.get("Q8_ORIGIN_FLAVOR", "origin")
if FLAVOR not in ("origin", "far"):
    raise SystemExit("expected origin or far")
TARGET = f"q8_pi_sd_{FLAVOR}"
BUILD = f"q8{FLAVOR}27"


def accepted(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{REV}:{VI}/{name}"], cwd=HERE, text=True
    )


vi = {"__name__": "accepted_vi", "__file__": str(HERE / "stream.py")}
exec(compile(accepted("stream.py"), f"{VI}/stream.py", "exec"), vi)
replace = vi["replace"]


class Inputs:
    def __fspath__(self):
        return str(HERE)

    __str__ = __fspath__

    def __truediv__(self, name):
        return Input(name)


class Input:
    def __init__(self, name):
        self.name = name

    def read_text(self):
        text = accepted(self.name)
        if self.name == "placement.h":
            text = replace(text, "QUARTET_LOW = 0x00080000, QUARTET_HIGH = 0x00180000",
                           "QUARTET_LOW = 0x00100000, QUARTET_HIGH = 0x00200000")
            return replace(text, """    if (band < 22)
        return 0xb8000 + (band - 8) * STRIDE;
    return 0x1b8000 + (band - 22) * STRIDE;""", """    if (band < 17)
        return 0x80000 + (band - 8) * STRIDE;
    return 0x138000 + (band - 17) * 0xd000;""")
        if self.name == "host.inc":
            return replace(text, """            if (b < 4)
                ok &= lo == 0x80000 + b * 0xe000 + (arm->high ? 0x100000 : 0);
            if (b >= 8)
                ok &= pi_phys(b, false) == pi_phys(b, true);""", """            if (b < 8)
                ok &= lo == 0x100000 + (b % 4) * 0xe000 +
                            ((arm->high != (b >= 4)) ? 0x100000 : 0);
            else
                ok &= lo == (b < 17 ? 0x80000 + (b - 8) * 0xe000
                                    : 0x138000 + (b - 17) * 0xd000);""")
        return text


vi["HERE"] = Inputs()
base = vi["base"]


original_overlay = vi["run_overlay"]


def run_overlay(text):
    # Keep the status strings the same size so only the framebuffer moves.
    identity = TARGET + (r"\0" * 3 if FLAVOR == "far" else "")
    return replace(original_overlay(text), 't64_status_init("q8_pi_sd_vi"',
                   f't64_status_init("{identity}"')


vi["run_overlay"] = run_overlay


def makefile():
    text = vi["makefile"]().replace("q8_pi_sd_vi", TARGET).replace("q8vi27", BUILD)
    text = replace(text, "T64 Q8 PI SD VI", f"T64 Q8 PI SD {FLAVOR.title()}")
    if FLAVOR == "far":
        text = replace(text, r"KEEP(*(.pi_arena))\n",
                       r"KEEP(*(.pi_arena))\n    }\n    .vi_gap 0x80244000 (NOLOAD) : {\n        . += 0x100000;\n")
    return text


def main():
    command = sys.argv[1]
    if command == "guest":
        if FLAVOR == "far":
            print('#undef T64_BUILD_SHA')
            print(r'#define T64_BUILD_SHA "q8far27\0\0\0"')
        base["guest"]()
    elif command == "period":
        sys.stdout.buffer.write(base["fixture"]())
    elif command == "makefile":
        print(makefile(), end="")
    elif command == "build":
        script = replace(accepted("build.sh"), "q8_pi_sd_vi.z64", TARGET + ".z64")
        subprocess.run(["bash", "-c", script, "origin", *sys.argv[2:]], cwd=HERE, check=True)
    elif command == "verify":
        rom = Path(sys.argv[2]).read_bytes()
        assert len(rom) == 0x6e0000 and rom[0x80000:] == base["fixture"]()
        assert all(tag in rom for tag in (b"T64STATUS1", b"T64WORK1", BUILD.encode(), TARGET.encode()))
        print(f"ROM period exact [0x80000,0x6e0000), status tags present for {BUILD}")
    else:
        sys.stdout.write(vi["source"](command))


if __name__ == "__main__":
    main()
