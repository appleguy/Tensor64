"""Opt-in Q6D entry for a single prepared vector and exclusive DMEM epoch.

Apply to the expanded q6_down.consumer output. The original entry remains
available for alternating consumers. This is specific to the scheduled pin.
"""
from pathlib import Path

PIN = "cfa27de165f9d8853d069ed8ae3be020dafe2532e20e55b5023ae37711b402b1"
HERE = Path(__file__).resolve().parent


def _once(data, old, new):
    if data.count(old) != 1:
        raise ValueError("Q6D residency seam missing or ambiguous: " + old[:50])
    return data.replace(old, new)


def consumer(unit, *, strip_zhash):
    if strip_zhash != PIN or "tb_pk_q6d_step(" in unit:
        raise ValueError("apply once, only to the scheduled Q6D image")
    donor = (HERE / "q6_down.inc").read_text()
    start = donor.index("bool tb_pk_project_q6_down(")
    end = donor.index("#undef Q6D_FOLD", start)
    # Reuse the actual fold, SIG1 and both completion fences. Keep the
    # ordinary entry untouched. Only the activation transfers and PC differ.
    body = _once(donor[start:end], "bool tb_pk_project_q6_down(",
                 "static bool q6d_resident_band(bool warm, ")
    body = _once(body, """        data_cache_hit_writeback(act, JPD_STRIP_ACTIVATION_BYTES);
        if (!transfer(JPD_STRIP_ACTIVATION_ADDR, act, JPD_STRIP_ACTIVATION_BYTES, false) ||
            !transfer(JPD_STRIP_WEIGHT_ADDR,""", """        unsigned base = s * JPD_STRIP_ACTIVATION_BYTES;
        if (!warm) {
            data_cache_hit_writeback(act, JPD_STRIP_ACTIVATION_BYTES);
            if (!transfer(base, act, JPD_STRIP_ACTIVATION_BYTES, false)) goto fault;
        }
        if (!transfer(JPD_STRIP_WEIGHT_ADDR,""")
    body = _once(body, "= JPD_STRIP_ACTIVATION_ADDR;", "= base;")
    # 0x5c starts the v10/v12 constants after the in-place parity split.
    body = _once(body, "*SP_PC = JPD_STRIP_PC;", "*SP_PC = warm ? 0x5cu : JPD_STRIP_PC;")
    header = (HERE / "q6d_resident.h").read_text()
    control = (HERE / "q6d_resident.inc").read_text()
    return _once(unit, donor, donor[:end] + header + "\n" + body + donor[end:] + control)
