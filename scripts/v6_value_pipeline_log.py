"""V6VP signed Q8 expansion and ordered FP32 value reduction."""
from v6_value_q8_log import PLAN as VALUE_PLAN, read, verify_plan


END = "V6VP,END,mode=image_c,cases=8,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(VALUE_PLAN, arms="ci/pi/ca/pa/pa/ca/pi/ci", repeats=1)


def read_sp(rows, case):
    sp = read(rows, "SP", "id batches in out setup code lut guard_bad words_bad idle", "V6VP")
    enabled = case["impl"] == "p"
    expected = (96, 52224, 196608, 632, 1024) if enabled else (0, 0, 0, 0, 0)
    if (sp["id"] != case["id"]
            or (sp["batches"], sp["in"], sp["out"], sp["code"], sp["lut"]) != expected
            or sp["guard_bad"] or sp["words_bad"] or sp["idle"] != 1):
        raise ValueError(f"V6VP SP geometry, completion or guard mismatch at {case['id']}")
    # project_pipeline loads the code and LUT inside work. Preserve the
    # measured subset without adding it to the elapsed time again.
    if not sp["setup"] < case["work"] or bool(sp["setup"]) != enabled:
        raise ValueError(f"V6VP SP setup inconsistent with work at {case['id']}")
    return sp


def verify(lines):
    return verify_plan(lines, "V6VP", "v6pipe28", PLAN, END, FALLBACK, read_sp=read_sp)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.94
