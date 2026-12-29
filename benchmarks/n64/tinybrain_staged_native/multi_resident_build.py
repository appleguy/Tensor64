"""Build an ordinary multi-slot guest using solver-packed guarded expert slots."""

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import build
from codesign.tick_e2e.window_pack import pack, validate
from planned_resident_build import CART, PACKED_HASH, WINDOWS
from resident_expert_build import expert_map
from resident_frequency_build import frequency, configure, check_lookup, edit

HERE = Path(__file__).resolve().parent
NAME = "tinybrain_live_slots"
PINNED = "tinybrain_fixed_slots"
QUOTAS = (3, 3, 3, 3, 2, 2, 3, 2, 2, 3, 3, 3)
HALF = (0, 3, 6, 9, 10, 11)
EXCLUSIONS = ((0x108007FC, 0x11B3BA04), (0x120001FC, 0x12010204),
              (0x122007FC, 0x12D94804))


def geometry(*, extra_exclusions=(), assignments=None):
    objects = [
        dict(id=f"l{layer}s{i}", size=784384 if layer in HALF else 686080,
             alignment=2048, guard_before=4, guard_after=4)
        for layer, count in enumerate(QUOTAS) for i in range(count)
    ]
    windows = [dict(id=f"w{i}", start=CART+lo, end=CART+hi)
               for i, (lo, hi) in enumerate(WINDOWS)]
    exclusions = (*EXCLUSIONS, *extra_exclusions)
    if assignments is None:
        assignments = pack(objects, windows, exclusions)
    validate(objects, windows, exclusions, assignments)
    return dict(objects=objects, windows=windows, exclusions=exclusions, assignments=assignments)


def from_producer(doc, *, alternate=False):
    # Only the checked geometry reaches C. L10 plans, timestamps and observed
    # fixtures in the evidence package never feed guest selection or grants.
    if (doc.get("schema") != "t64.tick.multi-slot.v1"
            or doc.get("packed_image") != PACKED_HASH
            or doc.get("requires_live_grant") is not True
            or doc.get("quotas") != list(QUOTAS)):
        raise ValueError("producer evidence does not bind the deployed slot geometry")
    extra = ()
    if alternate:
        excluded = tuple(tuple(pair) for pair in doc["alternative_exclusions"])
        if excluded[:len(EXCLUSIONS)] != EXCLUSIONS:
            raise ValueError("alternate placement does not preserve existing exclusions")
        extra = excluded[len(EXCLUSIONS):]
    layout = geometry(assignments=doc["alternative" if alternate else "layout"],
                      extra_exclusions=extra)
    if (doc.get("objects") != layout["objects"] or doc.get("windows") != layout["windows"]
            or tuple(tuple(pair) for pair in doc["exclusions"]) != EXCLUSIONS):
        raise ValueError("producer objects, windows or exclusions differ")
    return layout


def layout_c(layout):
    objects, values = layout["objects"], layout["assignments"]
    validate(objects, layout["windows"], layout["exclusions"], values)
    starts = [sum(QUOTAS[:i]) for i in range(13)]
    bases = ",".join(f"{values[obj['id']]:#010x}u" for obj in objects)
    sizes = ",".join(str(obj["size"]) + "u" for obj in objects)
    indices = ",".join(map(str, starts))
    return f"""enum {{ MR_COUNT={len(objects)} }};
static const unsigned mr_base[MR_COUNT]={{{bases}}};
static const unsigned mr_size[MR_COUNT]={{{sizes}}};
static const uint8_t mr_start[13]={{{indices}}};
"""


def variant(unit, data, *, layout, policy, pinned=False):
    data = frequency(unit, data)
    if unit.name == "tinybrain.c":
        marker = "            s->residual[i] += sum;\n        }\n    }\n    return 0;\n}"
        data = edit(data, marker, marker.replace("    return 0;", "    mr_finish_wave();\n    return 0;"))
        return "extern void mr_finish_wave(void);\n" + data
    if unit.name != "native.c":
        return data
    start = data.index("/* A slot is private from begin through handback.")
    end = data.index("static inline int v8_image_c_begin(", start)
    runtime = (HERE / "multi_resident_runtime.inc").read_text()
    data = data[:start] + layout_c(layout) + edit(runtime, "MR_MAP_ROWS", expert_map()) + "\n" + data[end:]
    start = data.index("/* Each layer has exactly four candidates")
    end = data.index("extern enum v8x_result __real_v8x_execute", start)
    data = data[:start] + policy + (HERE / "multi_resident_binding.inc").read_text() + "\n" + data[end:]
    data = edit(data, "(void)rx_guards(c,false);", "mr_session(c,false);")
    data = edit(data, "!rx_guards(c,true) || ", "")
    data = edit(data, "if (!v8c_command(c,'i',0,0))", "mr_session(c,true);\n        if (!v8c_command(c,'i',0,0))")
    data = edit(data, "rx_address(lba,sectors,&source,&hit)", "mr_address(c,lba,sectors,ram,&source,&hit)")
    data = edit(data, "rx_publish(head,hit,bytes)", "mr_join(head,hit,bytes)")
    data = edit(data, "if (!c || !c->active) return -1;\n    v8c_idle(c);",
                "if (!c || !c->active) return -1;\n    if (mr_wave.active) v8c_retain(c,178);\n    v8c_idle(c);")
    data = edit(data, "c->quiesced=true;",
                "c->quiesced=true;\n    if (!c->failure) for (unsigned i=0;i<MR_COUNT;i++) mr_ready[i]=MR_EMPTY;")
    data = edit(data, "if (!rx_plan(p)) return V8X_READ;", """if (!MR_SP_JOINED) v8c_retain(&controller,179);
    if (!mr_bind(p)) { v8c_fail(&controller,176); return V8X_READ; }""")
    marker = "enum v8x_result rc=__real_v8x_execute(p,live,grant,cb,ctx);"
    data = edit(data, marker, marker + """
    if (rc!=V8X_OK) {
        if (mr_wave.started) v8c_retain(&controller,178);
        mr_wave.active=false;
        v8c_fail(&controller,176);
    }""")
    i = data.index("if (i>=2 && (rx_layers!=12")
    end = data.index("rh.phase=i;", i)
    data = data[:i] + """if (i>=2 && (mr_wave.active || mr_layers!=12)) v8c_fail(&controller,174);
    mr_layers=0;
    """ + data[end:]
    i = data.index("    if (i) for (unsigned j=0;j<12;j++)")
    end = data.index("    report_ops(i);", i)
    data = data[:i] + data[end:]
    marker = "for (unsigned j=0;j<end;++j) report(j);"
    data = edit(data, marker, marker + "\n    if (!bad && controller.quiesced) mr_report(end-1);")
    if pinned:
        data = edit(data, "    mr_choose(fan,mr_wave.prior,mr_wave.next_id,count);",
                    "    if (rh.phase==1) mr_choose(fan,mr_wave.prior,mr_wave.next_id,count);")
        data = data.replace("TBLS,WAVE,", "TBLF,WAVE,")
    tag, build_id, target = ("TBLF", "tblf28", PINNED) if pinned else ("TBLS", "tbls28", NAME)
    return (data.replace("TBRF,", f"{tag},").replace('"TBRF"', f'"{tag}"')
            .replace('"tbrf28"', f'"{build_id}"')
            .replace('"tinybrain_staged_resident_frequency"', f'"{target}"'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("layout", "emit", "build"))
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--producer-evidence", type=Path, help="read only the checked producer geometry")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pinned", action="store_true", help="retain initial prefill pins through handback")
    args = parser.parse_args()
    if (args.action == "build") != bool(args.output) or (
        args.output and args.output.parent != Path("/Volumes/NVM/T64-build")
    ):
        parser.error("build requires a fresh --output directly under /Volumes/NVM/T64-build")
    if args.action != "layout" and not args.policy:
        parser.error("emit and build require the producer's --policy include")
    try:
        layout = (from_producer(json.loads(args.producer_evidence.read_text()))
                  if args.producer_evidence else geometry())
        if args.action == "layout":
            print(json.dumps(layout, indent=2))
            return
        configure("all")
        check_lookup()
        policy = args.policy.read_text()
        if "static inline void mr_choose(" not in policy:
            raise ValueError("missing producer mr_choose ABI")
        adapt = partial(variant, layout=layout, policy=policy, pinned=args.pinned)
        native = build.HERE / "native.c"
        if args.action == "emit":
            sys.stdout.write(adapt(native, build.source(native)))
        else:
            build.MAC, build.NAME = str(args.output), PINNED if args.pinned else NAME
            build.build(mixed=True, adapt=adapt)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"multi resident: {error}\n")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
