"""TBJC primary. Replay the compiled slot choices from prior owners and current demand."""
try:
    from tinybrain_joint_placement_log import validate_placed
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_placed = run_path(str(Path(__file__).with_name("joint_placement_receipt.py")))["validate_placed"]


# placement.json, canonical TBJP PLACE rows. The runner streams this module
# without a checkout. Never derive either the plan or the policy from WAVE.
PLACE_PIN = "4f7b33b460d80efc6c91247aa91dc00bf5baf25158146604218d5232e9fd49ef"
# carry_policy.inc stores 1-based rank nibbles. Only HALF rank 2 can change.
EXCHANGE = ((2,), (), (), (2,), (), (), (2,), (), (), (2,), (2,), (2,))


def validate(lines, *, physical=True):
    return validate_placed(lines, physical=physical, tag="TBJC", build="tbjc29",
                           pin=PLACE_PIN, exchange=EXCHANGE)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
