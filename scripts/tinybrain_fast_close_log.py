"""Decode the TBFC diagnostic; reject failed handback for reviewed recovery."""
import re

PREFIX = "TBFC,"
END_PREFIX = "TBFC,END,"


def verify(lines):
    rows = [line for line in lines if line.startswith(PREFIX)]
    pats = [r"TBFC,BOOT,build=tbfc28,memory=8388608,boot=0x([0-9a-f]{8}),available=([01])",
            r"TBFC,PI,at=before,tuple=0x([0-9a-f]{8}),status=0x([0-9a-f]{8}),armed=([01])",
            r"TBFC,PI,at=exit,tuple=0x([0-9a-f]{8}),status=0x([0-9a-f]{8}),armed=([01])",
            r"TBFC,PI,at=reopen,tuple=0x([0-9a-f]{8}),status=0x([0-9a-f]{8}),armed=([01])",
            r"TBFC,OFF,sampled=([01]),raw=0x([0-9a-f]{8}),pi_after=0x([0-9a-f]{8}),restored=([01]),error=([01]),denied=([0-9]+)",
            r"TBFC,END,mode=([^,]+),reason=([^,]+),generated=0,positions=23,calls=([0-9]+),sectors=([0-9]+),release=(-?[0-9]+),reopen=(-?[0-9]+),restored=([01]),ok=([01])"]
    if len(rows) != len(pats):
        raise ValueError("TBFC incomplete or duplicate records")
    matched = [re.fullmatch(p, row) for p, row in zip(pats, rows)]
    if not all(matched):
        raise ValueError("TBFC malformed records")
    boot, before, exited, reopened, off, end = [m.groups() for m in matched]
    if (boot[1] != "1" or end != ("sd", "checked", "2", "3", "0", "0", "1", "1")
            or off[0] != "1" or off[3:] != ("1", "0", "0")
            or before[0] != boot[0] or reopened[0] != boot[0]
            or before[2] != "0" or reopened[2] != "0" or int(off[1], 16) >> 16 != 0x5b00):
        raise ValueError("TBFC failed observation or handback; preserve raw log")
    return {"terminal": rows[-1], "boot": rows[0], "before": rows[1], "exit": rows[2],
            "reopen": rows[3], "endpoint": rows[4], "timing_usable": False}
