"""Late-link packed attention retention onto an observed whole-run bundle."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import planner_build


def _document(path):
    return json.loads(path.read_text())


def _usb_seam(path):
    spec = importlib.util.spec_from_file_location("bounded_tx", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load bounded USB integration")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def link(bundle, plan, *, output, symbol_map, usb, scout=False):
    from joint_placement_v8 import USB_WINDOW, front_placement
    from joint_rdram_packed import bind_floorplan

    config = _document(bundle)
    paths = {key: (bundle.parent / path).resolve() for key,path in config["inputs"].items()}
    placement = _document(paths["placement"])
    description = _document(paths["model-description"])
    case = plan["cases"][plan["selected_case_id"]]
    if usb is None and (not scout or not any(
            lo <= 0x13800000 and hi >= 0x14000000 for lo, hi in case["cart"]["exclusions"])):
        raise ValueError("stock USB requires a sizing link with the whole USB/save window excluded")
    if placement.get("placement") != front_placement(
            case["cart"], description, bounded_tx=None if usb is None else USB_WINDOW):
        raise ValueError("bundle placement does not match the selected full expert-front policy")
    retention = bind_floorplan(plan, placement, scout=scout)
    summary, flags = planner_build.options(bundle, config=config,
        workload=(bundle.parent / config["workload"]).resolve(),
        route_cpu="paired", sizing=scout)
    if usb is not None:
        flags = [*flags, "--placement-grant", str(bundle.parent/"grant.json")]
    if not config.get("observe") or not config.get("strict_tickets"):
        raise ValueError("packed retention requires observed, strict transport custody")
    import joint_guest_build as guest
    if "rdram_dense" not in _document(paths["kernel-choices"]):
        raise ValueError("packed retention requires the existing dense and WATER binding")

    indices = retention.verify_schedule(_document(paths["token-waves"]))
    retention.verify_cold(_document(paths["cold-schedule"]),_document(paths["split-schedule"]))
    original = guest.build.build

    def verify(nm):
        ranges = retention.verify(nm)
        from joint_precision_v8 import symbols
        base, end = symbols(nm)["jpk_store"]
        print(json.dumps({"packed_guarded_ranges":ranges,"nonretained_bss":base,
                          "water_bss":end,"retained_bytes":retention.capacity},
                         sort_keys=True), flush=True)
        if usb is not None:
            usb.verify(nm)

    def late_build(*, adapt, link_inputs, **kwargs):
        def source(unit, data):
            data = retention.apply(unit, adapt(unit, data), indices)
            if unit.name == "native.c":
                data = "#define T64_PACKED_FRONT_BOUND 1\n" + data
            return data if usb is None else usb.apply(unit, data)

        def final_link(cmd, sdk):
            if link_inputs:
                cmd = link_inputs(cmd, sdk)
            return cmd if usb is None else usb.link(cmd, sdk, guest.build.NAME)

        if usb is not None:
            usb.preflight(guest.build.remote, guest.build.SDK)
        return original(adapt=source,link_inputs=final_link,**kwargs)

    extra = ["--mixed-link-scout", "--scout-map"] if scout else ["--final-map"]
    old_argv = sys.argv
    guest.build.build = late_build
    try:
        sys.argv = [old_argv[0], *map(str, flags), "--observe", *extra, str(symbol_map),
                    "--output", str(output)]
        print(json.dumps({"packed_arm":"keep", "stock_usb_sizing":usb is None,
                          "input":summary}, sort_keys=True), flush=True)
        guest.main(link_checks=(verify,))
    finally:
        guest.build.build = original
        sys.argv = old_argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",required=True,type=Path)
    parser.add_argument("--layout",required=True,type=Path)
    parser.add_argument("--usb",type=Path,help="bounded USB module, required except for stock sizing")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--link-map",required=True,type=Path)
    parser.add_argument("--scout",action="store_true")
    args = parser.parse_args()
    if args.usb is None and not args.scout:
        parser.error("--usb is required for a final link")
    bundle = args.bundle.resolve()
    plan = _document(args.layout)
    if plan.get("schema") != "b50-full-memory-v1":
        parser.error("use the selected full-memory floorplan")
    os.environ["T64_Q6D_PAIR"] = "1"
    link(bundle,plan,output=args.output.resolve(),
         symbol_map=args.link_map.resolve(),usb=_usb_seam(args.usb.resolve()) if args.usb else None,
         scout=args.scout)


if __name__ == "__main__":
    main()
