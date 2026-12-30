"""Opt in after payload and optional clock lowering of packed_kernels.c."""
from pathlib import Path

STRIP = "cfa27de165f9d8853d069ed8ae3be020dafe2532e20e55b5023ae37711b402b1"


def consumer(source, binding):
    """Add a separate 64x512 HALF entry. Caller binds role 7 to page 3."""
    if binding.strip_backing != "scheduled":
        raise ValueError("Q6 down needs the scheduled strip")
    if ("tb_pk_project_q6_down(" in source or
            source.count("static void fold_strip(") != 1 or
            "JPD_STRIP_ACTIVATION_BYTES" not in source or
            "upload_code(sp, CODE_STRIP)" not in source):
        raise ValueError("apply once to the lowered packed kernel unit")
    return source + "\n" + Path(__file__).with_suffix(".inc").read_text()
