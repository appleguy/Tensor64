"""Build matched down read-ahead/serial guests with gate/up read-ahead active."""

import argparse
from functools import partial
from pathlib import Path
import subprocess
import sys

import ahead_resident_build as ahead
from resident_frequency_build import edit

build = ahead.build
HERE = Path(__file__).resolve().parent
TARGET = {"active": ("TBDH", "tinybrain_down_active", 1),
          "serial": ("TBDG", "tinybrain_down_serial", 2)}
STATE = """
static volatile unsigned da_mode=DA_MODE;
static bool da_landing;
static unsigned da_pending;
static uint32_t da_tick;
static struct da_counts {
    unsigned cold,hit,fill,tail,serial,submit,claim,release,busy,ready;
    uint64_t issue,project,sample,busy_window,wait,window;
} da_counts[5];
"""


def variant(unit, data, *, down_policy, down_mode, **cfg):
    tag, target, mode = TARGET[down_mode]
    data = ahead.variant(unit, data, **cfg)
    if unit.name == "tinybrain.c":
        marker = "static int project_matrix("
        data = edit(data, marker, "extern void da_begin(unsigned,unsigned,unsigned,unsigned,const void *);\n"
                    "extern void da_release(void);\n" + marker)
        marker = "        if (!packet) goto fault;"
        data = edit(data, marker, marker + "\n        if (down) da_begin(layer,expert_id,row,bytes,packet);")
        return edit(data, "        if (down) {\n            if (half) ++measured.q6_down;",
                    "        if (down) {\n            da_release();\n            if (half) ++measured.q6_down;")
    if unit.name != "native.c":
        return data

    marker = "static inline int v8_image_c_begin("
    data = edit(data, marker, f"#define DA_MODE {mode}u\n" + STATE + "\n" + marker)
    marker = "    v8c_ahead_expect(c,lba,sectors);"
    data = edit(data, marker, """    if (da_landing || (da_pending &&
        (!v8c_ahead_pending() || owner!=7 || !mr_wave.active || da_pending!=mr_wave.next)))
        v8c_retain(c,180);
""" + marker)
    data = edit(data, """        if (owner!=5 || head!=3 || hit || source!=V8C_CART)
            v8c_retain(c,180);
        if (v8c_ahead_join(c,lba,sectors)) v8c_retain(c,180);""",
                """        if ((owner!=(da_pending ? 7u : 5u)) || head!=3 || hit || source!=V8C_CART)
            v8c_retain(c,180);
        uint64_t before=c->sd_ticks;
        if (v8c_ahead_join(c,lba,sectors)) v8c_retain(c,180);
        if (da_pending) {
            ++da_counts[rh.phase].claim;
            da_counts[rh.phase].wait+=c->sd_ticks-before;
            da_pending=0;
        }""")
    marker = "    v8c_ahead_finish(c);"
    data = edit(data, marker, "    if (da_landing || da_pending) v8c_retain(c,180);\n" + marker)
    marker = "extern enum v8x_result __real_v8x_execute("
    runtime = (HERE / "down_resident_guest.inc").read_text()
    data = edit(data, marker, down_policy + "\n" + runtime + "\n" + marker)
    data = edit(data, "    aa_original=NULL;",
                "    if (da_landing || da_pending) v8c_retain(&controller,180);\n    aa_original=NULL;")
    data = edit(data, "        aa_report(end-1);", "        aa_report(end-1);\n        da_report(end-1);")
    return (data.replace("TBAH,", tag + ",").replace('"TBAH"', f'"{tag}"')
            .replace('"tbah28"', f'"{tag.lower()}28"')
            .replace('"tinybrain_ahead_active"', f'"{target}"'))


def configuration(args):
    args.mode = "active"
    cfg = ahead.configuration(args)
    cfg["transport"] = "#define V8C_AHEAD_DOWN 1\n" + cfg["transport"]
    return dict(cfg, down_policy=args.down_policy.read_text(), down_mode=args.down_mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("emit", "build"))
    parser.add_argument("--down-mode", choices=tuple(TARGET), required=True)
    for name in ("policy", "template", "transport", "producer-evidence", "down-policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.action == "build") != bool(args.output) or (args.output and args.output.parent != Path(ahead.BASE)):
        parser.error("build requires a fresh --output directly under " + ahead.BASE)
    try:
        adapt = partial(variant, **configuration(args))
        native = build.HERE / "native.c"
        if args.action == "emit":
            sys.stdout.write(adapt(native, build.source(native)))
        else:
            build.MAC, build.NAME = str(args.output), TARGET[args.down_mode][1]
            build.build(mixed=True, adapt=adapt)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"down resident: {error}\n")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
