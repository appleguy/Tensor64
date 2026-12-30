"""Whole-v6 uses two landings and one LIST handback on TBDL and TBDS."""
try:
    from tinybrain_joint_session_log import _validate_session
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    _validate_session = run_path(str(Path(__file__).with_name("joint_session_receipt.py")))["_validate_session"]


ROM = "5997c40d93fc4abf77fcdf14d1f97a8f13ff672ee9db3834c2008b90d01b672e"
COLD_ROM = "44d0c36fb1c70ee89946adc10e2261a0932edc923fe193126a1db5dac14b019f"
STRICT_ROM = "54aad2381c8b4e864100acf7f511f2a5bf25f5263f86b4add78199ec8d08dfa2"
SPLIT_ROM = "2bee3948f5ab24d3b3de1fc2f30ee51f38ab7c5200670b1ab9956b7aec9f5cf6"
REBOUND_ROM = "4320c5d65478d3ca156044c51a0cf4d027c1336b43066e43017b84b4beb3d3c3"


def validate(lines, *, physical=True, rom_zhash, cold=False, strict=False):
    # The AUX word, build string and counters cannot identify the linked
    # schedule. Require the capture runner's independently verified ROM.
    if type(cold) is not bool or type(strict) is not bool or (strict and not cold):
        raise ValueError("TBDL strict tickets require the cold schedule")
    expected = STRICT_ROM if strict else COLD_ROM if cold else ROM
    if rom_zhash != expected:
        raise ValueError("TBDL whole-v6 requires the selected fixture's exact ROM")
    result = _validate_session(lines, physical, "TBDL", 2)
    result.update(landings=2, offset=0x700, rom_zhash=rom_zhash, whole_cold=cold)
    if strict:
        result["strict_tickets"] = True
    return result


def validate_split(lines, *, physical=True, rom_zhash):
    """TBDS identifies the split link. Session totals do not count early posts."""
    if rom_zhash != SPLIT_ROM:
        raise ValueError("TBDS requires the checked split ROM")
    return _split(lines, physical, rom_zhash)


def validate_rebound(lines, *, physical=True, rom_zhash):
    """The rebound uses the TBDS wire with additional compile-time plans."""
    if rom_zhash != REBOUND_ROM:
        raise ValueError("TBDS rebound requires the checked rebound ROM")
    result = _split(lines, physical, rom_zhash)
    result["rebound"] = {
        "cold_dense_early_sd": None,
        "retained_expert_early_sd": None,
        "lifecycle_events": None,
    }
    return result


def _split(lines, physical, rom_zhash, *, early_pi=False, offset=0x700,
           attention_handoffs=(), prompt=23, tiles=(), placement_pin=None, suffix_early=None, q6_down=False,
           dense_early=True, serial=False, transition=False, head_only=False, decision_cap=None,
           native_retained=False, serial_head=False):
    if transition and serial:
        raise ValueError("transition probe requires two landings")
    landings = 1 if serial else 2
    result = _validate_session(lines, physical, "TBDS", landings, rolling=not serial, early_pi=early_pi,
                               attention_handoffs=attention_handoffs, prompt=prompt, tiles=tiles,
                               placement_pin=placement_pin, suffix_early=suffix_early,
                               q6_down=q6_down, dense_early=dense_early, transition=transition, head_only=head_only,
                               decision_cap=decision_cap, native_retained=native_retained,
                               serial_head=serial_head)
    result.update(landings=2 if head_only else landings, offset=offset, rom_zhash=rom_zhash,
                  whole_cold=True, strict_tickets=True, split=True)
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
