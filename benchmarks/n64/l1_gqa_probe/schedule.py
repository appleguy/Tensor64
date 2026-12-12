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


def short():
    """Partial V. v0 counts groups of 8. At most 4 LPVs into unused DMEM lanes.

    No DMA can be writing these lanes. The input tile always owns all 1024 B.
    The last MAC runs in the branch delay slot and all exits reach VSAR.
    """
    for first in (8,16):
        if first==16:
            yield "    addiu t4, t4, 512"
        i=0
        for line in chunk(first):
            if "vmacf" in line:
                i+=1
                if i%8==0 and not (first==16 and i==64):
                    yield "    addiu v0, v0, -1"
                    yield "    beqz  v0, .Lextract"
            yield line


if __name__ == "__main__":
    from pathlib import Path
    Path("obj/short.inc").write_text("\n".join(short())+"\n")
    for first in (8,16):
        Path(f"obj/dot{first}.inc").write_text("\n".join(chunk(first))+"\n")
