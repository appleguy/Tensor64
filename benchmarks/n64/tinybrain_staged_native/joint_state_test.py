"""Compare fixed b10 execution before and after binding the selected state homes."""

import argparse
import json
from pathlib import Path

import joint_carry_v8 as carry
import joint_fill_v8 as fill
import joint_guest_build as guest
from joint_guest_test import emitted_sd
from joint_placement_test import b10, check
import joint_prompt_test as prompt_test
import joint_prompt_v8 as prompt
import joint_state_v8 as state
from resident_frequency_build import edit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    guest.options(p)
    p.add_argument("--b10-routes", type=Path, required=True)
    p.add_argument("--b10-score", type=Path, required=True)
    args = p.parse_args()
    doc = json.loads(args.homes.read_text())
    homes = state.load(doc)
    assert state.moved(homes)
    for bad in ({"state": doc["state"]}, {**doc, "state_bank": [0, 8]}):
        try:
            state.load(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted inconsistent state bank")

    unit = guest.build.HERE/"native.c"
    cfg = guest.configuration(args)
    native = guest.variant(unit, guest.build.source(unit), **cfg)
    prompt.check_selector(args.carry_policy, "fixed")
    native = carry.apply(native, carry.load(args.carry_policy, args.carry_actions))
    native = fill.apply(native, fill.load(args.fill_schedule), args.fill_mode)
    native = prompt.apply(native, prompt.B10, "fixed")
    moved = state.apply(native, homes)
    prompt_test.check_stop(moved)

    feed, phases = b10(args.b10_routes, args.b10_score)
    def instrument(source):
        source = edit(source, "clocks[5][10]", "clocks[JP_PHASES+1][10]")
        return prompt.constants(prompt.B10)+prompt_test.fill_checks.fixture(
            source, fill_on=True, phases=phases)

    old = emitted_sd(native, feed, phases, instrument=instrument)
    new = emitted_sd(moved, feed, phases, instrument=instrument)
    assert old==new.replace("TBJM,", "TBJK,")
    io,_ = check(old.replace("TBJK,", "TBJP,"), cfg["placement"], phases)
    assert "joint SD fault kept pending and current consumer" in new
    print("matched full fixed b10 receipts and SD/PI keys, addresses, bytes, and custody")
    print("expert SD bytes", sum(row[2] for row in io), "expert PI bytes", sum(row[4] for row in io))


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
