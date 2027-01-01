"""Host contract for console-suite Domain 1 timing. Gateware identity is declared."""
from __future__ import annotations

DEFAULT = "pwd0"
PROFILES = {
    "pwd0": ("sc64-fast", (40, 0, 15, 0)),
    "e3fix": ("E3fix-ceea59df", (5, 3, 15, 0)),
    "stock": ("stock", (5, 4, 15, 0)),
}
SCHEMA = "t64_rdram_console_suite_build_receipt_v2"
HISTORICAL = "t64_rdram_console_suite_build_receipt_v1"
BOOT = (64, 18, 7, 3)


def describe(name):
    gateware, dom1 = PROFILES[name]
    return {"profile": name, "required_gateware": gateware, "dom1": list(dom1)}


def profile(receipt):
    if receipt.get("schema") != SCHEMA:
        raise ValueError("expected an explicit console suite v2 PI receipt")
    spec = receipt.get("pi")
    if not isinstance(spec, dict) or spec.get("profile") not in tuple(PROFILES):
        raise ValueError("missing or unknown PI profile")
    name = spec["profile"]
    if spec != describe(name) or any(type(x) is not int for x in spec["dom1"]):
        raise ValueError("PI tuple and gateware disagree with profile")
    if not str(receipt.get("build_id", "")).endswith("-" + name):
        raise ValueError("build identity lacks PI profile")
    return name


def deployment_profile(receipt, installed):
    name = profile(receipt)
    if installed != PROFILES[name][0]:
        raise ValueError(f"installed gateware must match {PROFILES[name][0]} for this ROM")
    return name


def validate_windows(rows, manifest, receipt, *, historical_isolation=False):
    # v1 stock receipts predating per-window timing did not contain PIWINDOW
    # records. The separate historical isolation build hardcoded stock PWD4.
    if receipt.get("schema") == HISTORICAL:
        if "pi" in receipt or str(receipt.get("build_id", "")).endswith(tuple("-" + n for n in PROFILES)):
            raise ValueError("new PI manifest cannot use the historical schema")
        if not rows and not historical_isolation:
            return "historical-boot"
        name = "stock"
    else:
        name = profile(receipt)
    phase = bytes(reversed(PROFILES[name][1])).hex()
    restore = bytes(reversed(BOOT)).hex()
    expected = {(c["name"], str(i)) for c in manifest["cases"] for i in range(manifest["reps"])}
    seen = set()
    for row in rows:
        key = row.get("case"), row.get("rep")
        if key in seen or key not in expected:
            raise ValueError(f"duplicate or unexpected PI window {key}")
        seen.add(key)
        if row.get("phase") != phase or row.get("restore") != restore:
            raise ValueError(f"PI phase or restore readback mismatch at {key}")
    if seen != expected or not expected:
        raise ValueError("missing PI windows")
    return name if receipt["schema"] == SCHEMA else "historical-pwd4"

