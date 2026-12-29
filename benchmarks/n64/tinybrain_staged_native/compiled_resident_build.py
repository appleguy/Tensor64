"""Build the ordinary TBLJ guest with the checked Tick-compiled tie policy."""

import argparse
from functools import partial
from pathlib import Path
import subprocess
import sys

import build
from live_resident_build import check_cart, variant as live_variant
from resident_attention_build import check_lookup, configure, edit

HERE = Path(__file__).resolve().parent
NAME = "tinybrain_compiled_resident"


def compile_policy():
    policy = subprocess.check_output(
        [sys.executable, "-B", str(build.HERE / "producer_compile.py")], text=True)
    pin = (build.HERE / "producer_policy.inc").read_text()
    if policy != pin:
        raise ValueError("Tick compiler output differs from pinned producer_policy.inc")
    return policy


def variant(unit, data, *, base, policy):
    data = live_variant(unit, data, base=base)
    if unit.name != "native.c":
        return data
    start = data.index("static unsigned lr_choose(")
    end = data.index("/* Called only by the ordinary controller", start)
    data = data[:start] + policy + "\n" + data[end:]
    marker = "static bool lr_bind(const struct v8x_plan *p)"
    data = edit(data, marker, (HERE / "compiled_resident_witness.inc").read_text() + "\n" + marker)
    data = edit(data, "unsigned best=lr_choose(fan,lr_slots+p->layer);", """const struct lr_slot *prior=lr_slots+p->layer;
    unsigned best=lr_policy_choose(fan,prior->ready ? prior->expert : 24u);""")
    marker = "    lr_wave=(__typeof__(lr_wave))"
    data = edit(data, marker, """    if (!cr_observe(rh.phase,p->layer,prior,fan,best,lba)) return false;
""" + marker)
    data = edit(data, "    lr_commit(&controller);", """    lr_commit(&controller);
    cr_commit(rh.phase,lr_wave.layer,lr_wave.hit);""")
    marker = '    debugf(TAG ",LIVE,'
    data = edit(data, marker, "    if (!bad && controller.quiesced) cr_report(end-1);\n" + marker)
    return (data.replace("TBLC,", "TBLJ,").replace('"TBLC"', '"TBLJ"')
            .replace('"tblc28"', '"tblj28"')
            .replace('"tinybrain_live_resident"', f'"{NAME}"'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("emit", "build"))
    parser.add_argument("--candidate-cart-base", type=lambda s: int(s, 0), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        check_cart(args.candidate_cart_base)
        if (args.action == "build") != bool(args.output) or (
            args.output and args.output.parent != Path("/Volumes/NVM/T64-build")
        ):
            raise ValueError("build requires a fresh --output directly under /Volumes/NVM/T64-build")
        configure("all")
        check_lookup()
        adapt = partial(variant, base=args.candidate_cart_base, policy=compile_policy())
        native = build.HERE / "native.c"
        if args.action == "emit":
            sys.stdout.write(adapt(native, build.source(native)))
        else:
            build.MAC, build.NAME = str(args.output), NAME
            build.build(mixed=True, adapt=adapt)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"compiled resident: {error}\n")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
