"""Whole-v6 uses the two-landing TBDL wire, including the one LIST handback."""
try:
    from tinybrain_joint_session_log import _validate_session
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    _validate_session = run_path(str(Path(__file__).with_name("joint_session_receipt.py")))["_validate_session"]


ROM = "5997c40d93fc4abf77fcdf14d1f97a8f13ff672ee9db3834c2008b90d01b672e"
COLD_ROM = "44d0c36fb1c70ee89946adc10e2261a0932edc923fe193126a1db5dac14b019f"


def validate(lines, *, physical=True, rom_zhash, cold=False):
    # The AUX word, build string and counters cannot identify the linked
    # schedule. Require the capture runner's independently verified ROM.
    if type(cold) is not bool or rom_zhash != (COLD_ROM if cold else ROM):
        raise ValueError("TBDL whole-v6 requires the selected fixture's exact ROM")
    result = _validate_session(lines, physical, "TBDL", 2)
    result.update(landings=2, offset=0x700, rom_zhash=rom_zhash, whole_cold=cold)
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
