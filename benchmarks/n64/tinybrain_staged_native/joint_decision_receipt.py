"""TBDL. The AUX word and wire tag are shared across decision links."""
try:
    from tinybrain_joint_session_log import _validate_session
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    _validate_session = run_path(str(Path(__file__).with_name("joint_session_receipt.py")))["_validate_session"]


# Preserve the original single/two comparison even for an early STOP.
ROM_BY_LANDINGS = {
    1: "7a459b27cec8fb44380c6d507f3740068ec5894f038fe8f5d7ef35f4c23e39ca",
    2: "5f7c0830c1bfa6f6ee3990af3640425adcd90416885f2f4840d694780f45aae4",
}

# The wire has no address field. These offsets from jp_landing_arena are
# linked properties of the new pair, selected by fixture and verified ROM.
ROM_BY_OFFSET = {
    0x280: "e9f8d023f29b59862c75da2ccc7db562deeb13fa4f320a5b30ab8e8531d7cffa",
    0x700: "c598703068d35f576aa5cf26b04558050365a692648f6ed74b99f83a4f4c8a0a",
}


def validate(lines, *, physical=True, landings, rom_zhash, offset=None):
    if type(landings) is not int or landings not in ROM_BY_LANDINGS:
        raise ValueError("TBDL requires one or two landings")
    if offset is not None:
        if (landings != 2 or type(offset) is not int or offset not in ROM_BY_OFFSET or
                rom_zhash != ROM_BY_OFFSET[offset]):
            raise ValueError("TBDL requires the exact two-landing ROM for the selected offset")
    elif rom_zhash != ROM_BY_LANDINGS[landings]:
        raise ValueError("TBDL requires the exact ROM for the selected landing count")
    result = _validate_session(lines, physical, "TBDL", landings)
    result.update(landings=landings, rom_zhash=rom_zhash)
    if offset is not None:
        result["offset"] = offset
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
