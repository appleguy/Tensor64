"""TBKR/TBKS. TBRW actions and arithmetic with range or prior-scale cleaning."""
import argparse
from pathlib import Path
import subprocess

import joint_guest_build as guest
import joint_attention_v8 as attention
import joint_precision_v8 as precision
import joint_ring_cache
import joint_ring_v8 as ring
from resident_frequency_build import edit

ARMS = {"range": ("TBKR", 5), "scale": ("TBKS", 4)}
DONOR = "cdfc085173e0581079e8957751428cb98da310e3"


def cache_arm(data, arm):
    """Keep both paths live, with the same shape history even in the control."""
    tag, mode = ARMS[arm]
    data = edit(data, "dc_mode=4;", f"dc_mode={mode};")
    data = edit(data, "mode!=3 && mode!=4", "mode!=5 && mode!=4")
    data = edit(data, "    if (!prior || mode==3) {", """    if (mode==5) {
        data_cache_hit_writeback_invalidate(ram,bytes);
        return code;
    }
    if (!prior) {""")
    # Keep the existing rolling fresh-AUX handshake on both builds.
    data = edit(data, '"tbrw29"', '"'+tag.lower()+'29"')
    return data.replace("TBRW", tag).replace("tinybrain_joint_attention_active",
                                             "tinybrain_rolling_"+arm)


def controller(name):
    return subprocess.check_output(
        ["git", "show", DONOR+":benchmarks/n64/tinybrain/v8_image_c_"+name+".h"],
        cwd=guest.build.N64, text=True)


def configure(root, arm):
    b = guest.build
    args = argparse.Namespace(
        policy=root/"multi_policy.inc", template=root/"ahead_policy.inc",
        down_policy=root/"down_policy.inc", head_policy=root/"head_pi_policy.inc",
        producer_evidence=root/"multi_actions.json", transport=b.CORE/"v8_image_c_ahead.h",
        controller=b.CORE/"v8_image_c_head_pi.h", abi=root/"joint_guest.h",
        actions=root/"joint_actions.inc", head_grants=2,
        placement_policy=root/"placement_policy.inc", placement=root/"placement.json",
        model_description=root/"description_v8.json", checked_lookup=True)
    cfg = guest.configuration(args)
    cfg.update(controller=controller("head_pi"), transport=controller("ahead"))
    control = controller("roll")
    print("LIST windows", ring.check_cart(control, cfg["placement"]))
    tables = ring.load((root/"ring_actions.inc").read_text(), "rolling", cfg["description"])
    actions = (root/"attention_actions.inc").read_text()
    plan = precision.load(root/"ring_linked.json", cfg["actions"], actions)
    cfg["actions"] = precision.action_source(cfg["actions"], plan.actions)
    actions = precision.attention_source(actions, plan)
    lookup = b.EXTRA["v8_lookup_generated.h"]

    def adapt(unit, data):
        data = guest.variant(unit, data, **cfg)
        data = attention.apply(unit, data, actions, "early")
        data = precision.apply(unit, data, plan)
        data = ring.apply(unit, data, "rolling", tables, control)
        data = joint_ring_cache.apply(unit, data, lookup=lookup, phases=5, scale=True, strip=False)
        return cache_arm(data, arm) if unit.name == "native.c" else data
    return adapt, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.parent != Path(guest.head.down.ahead.BASE):
        parser.error("use a fresh directory under "+guest.head.down.ahead.BASE)
    adapt, plan = configure(args.plan_dir, args.arm)
    b = guest.build
    b.NAME, b.MAC = "tinybrain_rolling_"+args.arm, str(args.output)
    b.build(mixed=True, adapt=adapt)
    nm = b.remote("cat", f"build/{b.NAME}.nm", directory=args.output, capture=True)
    # Only the original plan's relative offset survives relinking.
    print("linked", precision.verify_link(nm, None, scout_offset=plan.offset))
    print("dense landings", attention.verify_link(nm, None))


if __name__ == "__main__":
    main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
