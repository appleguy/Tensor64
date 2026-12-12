"""Emit LPV vectors four independent multiply-accumulates ahead of use.

Each element is a signed byte shifted left by 8. VMACF contributes twice
that product in the full accumulator. No accumulator read rounds the result.
"""


def chunk(first_register):
    for i in range(4):
        yield f"    lpv   $v{i:02d}, 0, {8*i}, t4"
    for i in range(64):
        if i < 60:
            j = i+4
            yield f"    lpv   $v{j%8:02d}, 0, {8*j}, t4"
        yield f"    vmacf $v29, $v{i%8:02d}, $v{first_register+i//8:02d}.e{i%8}"


if __name__ == "__main__":
    from pathlib import Path
    for first in (8,16):
        Path(f"obj/dot{first}.inc").write_text("\n".join(chunk(first))+"\n")
