"""Assemble the reviewed Q4 convert, Q6 fold and Q4 prepare loop orders."""

import re

from rebuild import payload_offset, tool


# Half-open linked instruction spans. The two Q6 cold paths are outside the
# overlays, including branches that re-enter the unchanged interior labels.
LOOPS = (
    ("q4f_unaligned", 0x800048A0, 0x800048FC, None),
    ("q4f_aligned", 0x80004908, 0x80004968, None),
    ("q6d_fold", 0x80005D24, 0x80005DF0, 0x80005E20),
    ("q6d_fold_constprop", 0x80005FCC, 0x80006098, 0x800060D0),
    ("fl_prepare_q4", 0x80042B1C, 0x80042BA8, None),
)
REGISTERS = re.compile(r"\b(zero|at|v[01]|a[0-3]|t[0-9]|s[0-8]|k[01]|gp|sp|fp|ra|f(?:[12]?\d|3[01]))\b")


def loop_spans(bin_dir, out, orders, reference):
    """Use the unmodified Peak3 ELF for exact preimages; apply_spans checks the candidate."""
    spans = []
    for name, start, end, cold_exit in LOOPS:
        listing = (orders / f"order_{name}.s").read_text()
        listing = "\n".join(line.partition("#")[0] for line in listing.splitlines())
        normalized = REGISTERS.sub(r"$\1", listing)
        # Padding is after the back-edge delay slot, so it never runs on
        # a taken loop and all external code stays at its original address.
        source = ('.set noreorder\n.set mips3\n.set noat\n.set nomacro\n'
                  '.section .loopsched,"ax",@progbits\n' + normalized + "\n.space 16,0\n")
        obj, linked, raw = (out / f"loop-{name}.{suffix}" for suffix in ("o", "elf", "bin"))
        tool(bin_dir, "as", "-EB", "-mabi=32", "--fatal-warnings", "-o", obj, "-", input=source.encode())
        symbols = [f"--defsym=L{cold_exit:08x}={cold_exit:#x}"] if cold_exit is not None else []
        tool(bin_dir, "ld", f"--section-start=.loopsched={start:#x}", "-e", f"{start:#x}",
             *symbols, "-o", linked, obj)
        tool(bin_dir, "objcopy", "-j", ".loopsched", "-O", "binary", linked, raw)
        code = raw.read_bytes()
        if len(code) != end - start:
            raise ValueError(f"{name} expanded beyond its original instruction span")
        offset = payload_offset(reference, start, len(code))
        spans.append((start, reference[offset:offset + len(code)], code))
    return spans

# — t64-build (gpt-6.2-sol, medium)
