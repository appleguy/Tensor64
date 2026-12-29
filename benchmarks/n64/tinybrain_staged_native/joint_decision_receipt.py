"""TBDL. The AUX word and wire tag are shared by both decision links."""
try:
    from tinybrain_joint_session_log import _validate_session
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    _validate_session = run_path(str(Path(__file__).with_name("joint_session_receipt.py")))["_validate_session"]


# Only the main links use the corrected one-grant session setup. Require
# the caller's independently verified image digest even for an early STOP.
ROM_BY_LANDINGS = {
    1: "7a459b27cec8fb44380c6d507f3740068ec5894f038fe8f5d7ef35f4c23e39ca",
    2: "5f7c0830c1bfa6f6ee3990af3640425adcd90416885f2f4840d694780f45aae4",
}


def validate(lines, *, physical=True, landings, rom_zhash):
    if (type(landings) is not int or landings not in ROM_BY_LANDINGS or
            rom_zhash != ROM_BY_LANDINGS[landings]):
        raise ValueError("TBDL requires the exact ROM for the selected landing count")
    result = _validate_session(lines, physical, "TBDL", landings)
    result.update(landings=landings, rom_zhash=rom_zhash)
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
