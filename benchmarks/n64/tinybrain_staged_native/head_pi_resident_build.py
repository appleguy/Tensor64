"""Build matched serial and overlapped PWD0 guests for resident head scans."""

import argparse
from functools import partial
from pathlib import Path
import subprocess

import down_resident_build as down
from resident_frequency_build import edit

build = down.build
HERE = Path(__file__).resolve().parent
TARGET = {"active": ("TBPH", "tinybrain_head_pi_active", 1),
          "serial": ("TBPG", "tinybrain_head_pi_serial", 2)}
COLD_LOOP = """    for (unsigned first=0;first<TB_VOCAB;first+=104) {
        unsigned rows=first==31928 ? 72 : 104;
        const void *p=fetch_projection(0,V8_HEAD,0,first,rows,D,V8_Q6_HALF);
        if (!p || !tb_pk_head_band(&state,first,p,rows*630u,rows)) goto fault;
        ++measured.heads;
    }"""
HOT_LOOP = """    bool resident=hp_open();
    if (resident) {
        for (unsigned i=0;i<HP_COUNT;i++) {
            const void *p=hp_read(i);
            if (!tb_pk_head_band(&state,hp_row(i),p,hp_valid(i),hp_rows(i))) goto fault;
            hp_release();
            ++measured.heads;
        }
    } else {
""" + "\n".join("    " + line for line in COLD_LOOP.splitlines()) + "\n    }"


def variant(unit, data, *, head_policy, controller, head_mode, **cfg):
    tag, target, mode = TARGET[head_mode]
    data = down.variant(unit, data, **cfg)
    if unit.name == "tinybrain.c":
        marker = "static int output_head("
        data = edit(data, marker, head_policy + """
extern bool hp_open(void);
extern const void *hp_read(unsigned);
extern void hp_release(void), hp_close(void), hp_abort(void);
""" + marker)
        data = edit(data, COLD_LOOP, HOT_LOOP)
        data = edit(data, "    ++measured.head_done;", "    if (resident) hp_close();\n    ++measured.head_done;")
        marker = '    return fail("packed output head");'
        return edit(data, "fault:\n    tb_pk_drain(&packed_sp);\n" + marker,
                    "fault:\n    hp_abort();\n    tb_pk_drain(&packed_sp);\n" + marker)
    if unit.name != "native.c":
        return data
    marker = "static inline int v8_image_c_begin("
    data = edit(data, marker, controller + "\n" + marker)
    marker = "    if (da_landing || da_pending) v8c_retain(c,180);"
    data = edit(data, marker, "    hp_abort();\n    v8c_hp_finish(c);\n" + marker)
    marker = "    v8c_ahead_expect(c,lba,sectors);"
    data = edit(data, marker, "    hp_abort();\n" + marker)
    marker = "static void packet_ready("
    data = edit(data, marker, "static _Alignas(64) uint8_t hp_second[65536];\n" + marker)
    marker = "if (ctx!=&controller || dst!=tbmd_packet() || !allowed(n))"
    data = edit(data, marker,
                "if (ctx!=&controller || (dst!=tbmd_packet() && (owner!=9 || dst!=hp_second)) || !allowed(n))")
    marker = "static void report_ops("
    runtime = (HERE / "head_pi_resident_guest.inc").read_text()
    data = edit(data, marker, f"#define HP_MODE {mode}u\n" + head_policy + "\n" + runtime + "\n" + marker)
    data = edit(data, "        da_report(end-1);", "        da_report(end-1);\n        hp_report(end-1);")
    data = edit(data, "static inline int v8_image_c_begin(", "void hp_abort(void);\nstatic inline int v8_image_c_begin(")
    return (data.replace("TBDH,", tag + ",").replace('"TBDH"', f'"{tag}"')
            .replace('"tbdh28"', f'"{tag.lower()}28"')
            .replace('"tinybrain_down_active"', f'"{target}"'))


def configuration(args):
    args.down_mode = "active"
    return dict(down.configuration(args), head_policy=args.head_policy.read_text(),
                controller=args.controller.read_text(), head_mode=args.head_mode)


def options(parser):
    for name in ("policy", "template", "transport", "producer-evidence", "down-policy",
                 "head-policy", "controller"):
        parser.add_argument("--" + name, type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-mode", choices=tuple(TARGET), required=True)
    options(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.parent != Path(down.ahead.BASE):
        parser.error("build requires a fresh --output directly under " + down.ahead.BASE)
    try:
        adapt = partial(variant, **configuration(args))
        build.MAC, build.NAME = str(args.output), TARGET[args.head_mode][1]
        build.build(mixed=True, adapt=adapt)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"head PI resident: {error}\n")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
