"""Build matched ordinary TBLF guests with one shared RDRAM landing."""

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import build
from multi_resident_build import from_producer, variant as pinned_variant
from resident_frequency_build import check_lookup, configure, edit

HERE = Path(__file__).resolve().parent
BASE = "/Volumes/NVM/T64-build"
TARGET = {"active": ("TBAH", "tinybrain_ahead_active", 1),
          "serial": ("TBAS", "tinybrain_ahead_serial", 2)}


def variant(unit, data, *, layout, pinned_policy, template, transport, mode):
    data = pinned_variant(unit, data, layout=layout, policy=pinned_policy, pinned=True)
    if unit.name != "native.c":
        return data
    tag, target, value = TARGET[mode]
    marker = "static inline int v8_image_c_begin("
    data = edit(data, marker, transport + "\n" + marker)
    marker = "    int head=(owner==5 || owner==7) ? mr_address"
    data = edit(data, marker, "    v8c_ahead_expect(c,lba,sectors);\n" + marker)
    marker = """    if (!hit) {
        if (!v8c_command(c,'I',lba,0)) return v8c_fail(c,6);
        selected=v8c_clock();
        if (!v8c_command(c,'s',source,sectors)) return v8c_fail(c,7);
        ready=v8c_clock();
        ++c->stages;
    }"""
    data = edit(data, marker, """    if (v8c_ahead_pending()) {
        if (owner!=5 || head!=3 || hit || source!=V8C_CART)
            v8c_retain(c,180);
        if (v8c_ahead_join(c,lba,sectors)) v8c_retain(c,180);
        /* The split charges the exposed SD wait. Keep the original PI rail. */
        t=selected=ready=v8c_clock();
    } else """ + marker.lstrip())
    marker = "    if (mr_wave.active) v8c_retain(c,178);"
    data = edit(data, marker, "    v8c_ahead_finish(c);\n" + marker)
    marker = "extern enum v8x_result __real_v8x_execute("
    guest = (HERE / "ahead_resident_guest.inc").read_text()
    adapter = f'#define AA_TAG "{tag}"\n#define AA_MODE {value}u\n' + """
_Static_assert(V8C_CART==0x12000200u && V8C_MAX==128,
               "ahead needs the pinned ordinary scratch geometry");
static void aa_start_transport(uint32_t lba,unsigned sectors)
{
    if (v8c_ahead_submit(&controller,lba,sectors)) v8c_retain(&controller,180);
}
static bool aa_release_transport(void)
{
    return v8c_ahead_poll(&controller)!=0;
}
"""
    data = edit(data, marker, template + "\n" + adapter + guest + "\n" + marker)
    marker = "    enum v8x_result rc=__real_v8x_execute(p,live,grant,cb,ctx);"
    data = edit(data, marker, """    if (aa_landing || aa_next_op || v8c_ahead_pending()) v8c_retain(&controller,180);
    aa_original=cb;
    struct v8x_callbacks wrapped=*cb;
    wrapped.read=aa_read;
    wrapped.release=aa_release;
    enum v8x_result rc=__real_v8x_execute(p,live,grant,&wrapped,ctx);
    if (aa_landing || aa_next_op || v8c_ahead_pending()) v8c_retain(&controller,180);
    aa_original=NULL;""")
    marker = "    if (!bad && controller.quiesced) mr_report(end-1);"
    data = edit(data, marker, """    if (!bad && controller.quiesced) {
        mr_report(end-1);
        aa_report(end-1);
    }""")
    return (data.replace("TBLF,", f"{tag},").replace('"TBLF"', f'"{tag}"')
            .replace('"tblf28"', f'"{tag.lower()}28"')
            .replace('"tinybrain_fixed_slots"', f'"{target}"'))


def configuration(args):
    configure("all")
    check_lookup()
    layout = from_producer(json.loads(args.producer_evidence.read_text()))
    return dict(layout=layout, pinned_policy=args.policy.read_text(),
                template=args.template.read_text(), transport=args.transport.read_text(),
                mode=args.mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("emit", "build"))
    parser.add_argument("--mode", choices=tuple(TARGET), required=True)
    for name in ("policy", "template", "transport", "producer-evidence"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.action == "build") != bool(args.output) or (args.output and args.output.parent != Path(BASE)):
        parser.error("build requires a fresh --output directly under " + BASE)
    try:
        adapt = partial(variant, **configuration(args))
        native = build.HERE / "native.c"
        if args.action == "emit":
            sys.stdout.write(adapt(native, build.source(native)))
        else:
            build.MAC, build.NAME = str(args.output), TARGET[args.mode][1]
            build.build(mixed=True, adapt=adapt)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"ahead resident: {error}\n")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
