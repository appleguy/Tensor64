"""Opt-in cache source pass for the checked split reader."""
import json
from pathlib import Path

from codesign.tick_e2e import joint_cache as cache
from joint_split_schedule import validate_actions
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent
LEGACY = "#define V8C_SPLIT_PREPARE dc_prepare\n#define V8C_SPLIT_ACCOUNT dc_account"
MACROS = """static bool jcb_boundary(const struct v8c_roll_transfer *, enum jc_phase);
#define V8C_SPLIT_PRE_WRITE(t) jcb_boundary(t, JC_BEFORE_WRITE)
#define V8C_SPLIT_POST_WRITE(t) jcb_boundary(t, JC_AFTER_WRITE)"""


def tables(split, cold):
    """Convert the selected action rows and their checked transfer sizes."""
    if (split["schema"] != "tick-split-v1" or split["image"] != cold["image"]
            or split["landing"] != cold["landing"]):
        raise ValueError("split cache inputs disagree on image or grant")
    lo, hi = split["landing"]
    grant = cache.Lease("landing", lo, hi)
    groups = {(g["layer"], g["role"]): g for g in cold["groups"]}
    by_id = {g["id"]: g for g in groups.values()}
    arrays = {}
    output = []

    def binding(chunk, packets, offset=0):
        if chunk["backend"] != "split":
            return
        first, count = chunk["first"], chunk["count"]
        sizes = tuple(p["pi_bytes"] for p in packets[first:first+count])
        if len(sizes) != count or any(n <= 0 or n % 512 or lo+n > hi for n in sizes):
            raise ValueError("split transfer outside cache grant")
        actions = chunk["actions"]
        validate_actions(count, actions)
        key = (sizes, tuple(tuple(row) for row in actions))
        if key not in arrays:
            replay = cache.Replay()
            for i, op, _, _ in actions:
                lease = str(i)
                if op == "PI_ISSUE":
                    replay.acquire(cache.Lease(lease, grant.start, lo + sizes[i]))
                    replay.begin(cache.Dma(i + 1, lease, lo, sizes[i]))
                elif op == "PI_JOIN_RESTORE":
                    replay.join(i + 1)
                elif op == "RELEASE":
                    replay.release(lease)
            arrays[key] = f"jcb_plan{len(arrays)}"
            output.append(cache.c_array(arrays[key], replay.finish()))
        return f"    [{offset+first}] = &{arrays[key]},"

    streams = {1: [], 2: []}
    lengths = {1: 0, 2: 0}
    def dense(name, length, entries):
        return f"static const struct jc_plan *const {name}[{length or 1}] = {{\n" + \
            "\n".join(entries or ["    0,"]) + "\n};"

    for chunk in split["chunks"]:
        group = by_id[chunk["id"]]
        kind = 1 if group["role"] == "head" else 2
        entry = binding(chunk, group["requests"], lengths[kind])
        if entry:
            streams[kind].append(entry)
        if chunk["first"] + chunk["count"] == len(group["requests"]):
            lengths[kind] += len(group["requests"])
    for kind, name in ((1, "head"), (2, "attention")):
        output.append(dense(f"jcb_{name}", lengths[kind], streams[kind]))
    for expert in split.get("experts", ()):
        layer = expert["layer"]
        packets = sorted((p for role in ("gate", "up", "down")
                          for p in groups[layer, role]["requests"]), key=lambda p: p["ordinal"])
        found = [binding(c, packets) for c in expert["chunks"]]
        output.append(dense(f"jcb_x{layer}", len(packets), [entry for entry in found if entry]))
    if split.get("experts"):
        output.append("static const struct jcb_index jcb_expert[] = {")
        output.extend(f'    [{e["layer"]}] = JCB_INDEX(jcb_x{e["layer"]}),' for e in split["experts"])
        output.append("};")
    return "\n".join(output)


def bind(split_path, cold_path, token):
    # The same loader validates coverage, group order, and current landing.
    import joint_split_schedule
    joint_split_schedule.load(split_path, cold_path, token)
    split, cold = [json.loads(p.read_text()) for p in (split_path, cold_path)]
    split, cold = joint_split_schedule.selected_tables(
        split, cold, ((w.layer, w.role) for w in token.waves))
    # Match the runtime's dense stream order, independent of JSON chunk order.
    split["chunks"] = [c for wave in token.waves for g in cold["groups"]
                       if (g["layer"], g["role"]) == (wave.layer, wave.role)
                       for c in split["chunks"] if c["id"] == g["id"]]
    code = tables(split, cold)
    runtime = (HERE / "joint_split_cache.inc").read_text().replace("/* JCB_TABLES */", code)
    header = Path(joint_split_schedule.__file__).with_name("joint_cache_actions.h").read_text()

    def apply(unit, source):
        if unit.name != "native.c":
            return source
        # dc_prepare always sets either the index bit or a prior shape.
        # Reserved code zero charges the planned range to primary DCACHE
        # without claiming a legacy full-index sweep in the SCALE histogram.
        source = edit(source, "if ((code&3u)<2) ++sc_uses",
                      "if (code && (code&3u)<2) ++sc_uses")
        source = edit(source, LEGACY, """
#ifndef JCB_TEST_OPS
#define TENSOR64_JC_LIBDRAGON 1
#endif
""" + header + "\nstruct v8c_roll_transfer;\n" + MACROS)
        anchor = "static unsigned js_committed_prefix(unsigned kind,unsigned visited)"
        source = edit(source, anchor, runtime + "\n" + anchor)
        source = edit(source, "        js.kind=kind;", """        js.kind=kind;
        jcb_plan=jcb_select();
        jcb_cursor=(struct jc_cursor){0};
        if (!jcb_plan) v8c_retain(c,276);""")
        source = edit(source, """    case JG_PI_JOIN_RESTORE:
        v8c_roll_split_join(c,&t);
        jvs_bytes+=p->bytes;
        break;""", """    case JG_PI_JOIN_RESTORE: {
        uint64_t before=c->cache_ticks;
        v8c_roll_split_join(c,&t);
        jcb_account(&t,c->cache_ticks-before);
        jvs_bytes+=p->bytes;
        break;
    }""")
        return edit(source, "        js.chunk=NULL;", """        if (!jc_done(&jcb_cursor,jcb_plan)) v8c_retain(&controller,277);
        js.chunk=NULL;
        jcb_plan=NULL;""")

    return apply
