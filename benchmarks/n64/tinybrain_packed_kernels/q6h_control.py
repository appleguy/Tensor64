"""Ordinary optional signed Q6 down residency. No workload names or price defaults.

This consumer supports exactly four active experts, with twelve 64-row
bands of 512-column signed HALF down per active expert. The planner passes
*only priced* whole epochs for all decode phases, plus
the union of other live DMEM bytes including gaps between calls. Empty epochs
or no compatible offer means the incumbent. A final binding must be identical
to the selection emitted for that link. Never use a sizing address at runtime.
"""
from pathlib import Path
import re

import q6d_resident as resident

HERE = Path(__file__).resolve().parent
_once = resident._once
SCHEMA = "q6h-control-v1"
RANKS = 4
HALF_DOWN = dict(lookup_role=7, format=2, bands=12, rows=64, cols=512,
                 valid_bytes=26880, padded_bytes=27136)


def _requests(epochs, live):
    if not isinstance(epochs, (tuple, list)) or any(
            type(i) is not int or i < 0 for i in epochs) or list(epochs) != sorted(set(epochs)):
        raise ValueError("Q6H needs ordered distinct whole epoch indices")
    if not isinstance(live, (tuple, list)):
        raise ValueError("declare other DMEM users over the whole lease")
    for pair in live:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2 or
                any(type(i) is not int for i in pair) or not 0 <= pair[0] < pair[1] <= 4096):
            raise ValueError("invalid Q6H external DMEM range")


def _epochs(description, program):
    from joint_imem_v8 import deployed_epochs
    ordered = list(deployed_epochs(description))
    if ordered != [tuple(map(tuple, e)) for e in program["epochs"]]:
        raise ValueError("Q6H requires the actual deployed epoch order")
    # A layer has ordered Q,K,V,O followed by one gate/up and one down
    # per service ordinal. Match the deployed iterator, never an expert ID.
    indices = [i for i, epoch in enumerate(ordered) if epoch == (("down_q6", HALF_DOWN["bands"]),)]
    roles = [(expert["layer"], rank, expert["roles"]["down"])
             for expert in description["expert_layers"] if expert["group"] == "HALF"
             for rank in range(description["top_k"])]
    return dict(zip(indices, roles, strict=True))


def bind(*, program, description, nm, epochs, live):
    """Return the portable value of kernel-choices.q6h or None before issue."""
    from joint_imem_v8 import verify_symbols
    from joint_precision_v8 import symbols
    from linked_pages_v8 import q6_down_choice
    from q6d_offer import offer

    _requests(epochs, live)
    if not epochs or description["top_k"] != RANKS or program.get("q4s_mask") != 63:
        return None
    # Different valid matrix geometries keep their original implementation.
    # Decline before a shape-specific page check or epoch-to-rank zip.
    layers = description["expert_layers"]
    for layer in layers:
        if layer["group"] == "Q4":
            continue
        role = layer["roles"]["down"]
        if layer["group"] != "HALF" or any(role[k] != v for k, v in HALF_DOWN.items()):
            return None
    if (program.get("strip_zhash") != resident.PIN or program.get("q4s_backing") != "qw"
            or q6_down_choice(program, description) != "scheduled"):
        return None
    if [e["layer"] for e in layers] != list(range(len(layers))):
        raise ValueError("Q6H layer ordinals disagree with service order")
    roles = _epochs(description, program)
    if any(i not in roles for i in epochs):
        return None

    homes = symbols(nm)
    if not all(name in homes for name in ("projection_input", "strip_raw")):
        return None
    act, raw = homes["projection_input"], homes["strip_raw"]
    if (not all(0x80000000 <= lo < hi <= 0x80800000 and lo % 16 == 0
                for lo, hi in (act, raw)) or (act[1]-act[0]) % 1680 or
            raw[1]-raw[0] != 2496 or act[0] < raw[1] and raw[0] < act[1]):
        return None
    linked = verify_symbols(nm, "scheduled", "qw")
    if linked != {k: tuple(v) for k, v in program.get("binding_backings", {}).items()}:
        return None
    src = act[0] - 0x80000000
    masks = [0]*len(layers)
    template = None
    for ordinal, index in enumerate(epochs, 1):
        layer, rank, role = roles[index]
        visits = [v for v in program["visits"] if v["epoch"] == index]
        # Temporary IDs witness only structural compatibility. The guest
        # assigns its own monotonic IDs after each successful preparation.
        grant = offer(program=program, role=role, visits=visits, activation_phys=src,
                      generation=ordinal, epoch=ordinal, fanout=1, live=live)
        if grant is None:
            return None
        layout = [dict(band=i, page=c.page, slab_pcs=list(grant.slab_pcs[i]),
                       inputs=list(map(list, c.inputs))) for i, c in enumerate(grant.calls)]
        if template is not None and layout != template:
            raise ValueError("inconsistent Q6H call shape")
        template = layout
        masks[layer] |= 1 << rank
    return dict(schema=SCHEMA, epochs=list(epochs), masks=masks, live=list(map(list, live)),
                activation_phys=src, strip_zhash=resident.PIN, strip=list(linked["strip"]),
                projection_input=list(act), strip_raw=list(raw), fanout=1,
                owner="packed_sp:projection_input[0]", generation="monotonic-after-prepare",
                grant="exclusive-through-joined-drain", fallback="ordinary-before-issue",
                lease=list(map(list, grant.lease)), visits=template)


def rebind(plan, *, program, description, nm, final=False):
    """Reject stale plans. Re-run bind on a new sized link if addresses moved."""
    fresh = bind(program=program, description=description, nm=nm,
                 epochs=plan["epochs"], live=plan["live"])
    if fresh is None or plan != fresh:
        raise ValueError("stale or incompatible Q6H selection")
    if final:
        # The SDK places the initialized const masks in read-only data.
        # Keep the writable-only workspace parser separate.
        sizes = re.findall(r"^[0-9a-f]+ ([0-9a-f]+) [rRdD] q6hc_masks$", nm, re.MULTILINE)
        if len(sizes) != 1 or int(sizes[0], 16) != len(plan["masks"]):
            raise ValueError("missing ordinary Q6H controller in final link")
    return fresh


def _controller(masks):
    return _once((HERE/"q6h_control.inc").read_text(), "Q6HC_MASKS", ",".join(map(str, masks)))


def _native(data, masks):
    if "jip_page[]={8,8,8,8,8,8,4,3};" not in data or "q6h_choice" in data:
        raise ValueError("Q6H requires the ordinary scheduled Q6D dispatch")
    # The linked V LUT has a fixed reservation. Preserve both const tables
    # after it, as in the verified observer, when present in this lowering.
    for name in ("jvt_head_keys", "jg_head_two"):
        decl = f" {name}[]"
        if decl in data:
            data = _once(data, decl, decl+f' __attribute__((section(".data.q6hc_{name}")))')
    entry = "static bool jip_project("
    data = _once(data, entry, (HERE/"q6d_resident.h").read_text()+"\n"+_controller(masks)+"\n"+entry)
    return _once(data, "bool ok=page==3u ? tb_pk_project_q6_down(",
                 "bool ok=page==3u ? q6hc_project(")


def _core(data):
    start = data.index("static int project_matrix(")
    end = data.index("\n}", start)+2
    fn = data[start:end]
    before = "    /* Prepare Q"
    fn = _once(fn, before, """    if (half && (q6hc_input || packed_sp.failed)) return fail("Q6H still owned");
""" + before)
    after = "    if (first==count) return 0;"
    fn = _once(fn, after, """    if (half && !q6hc_prepared(&packed_sp,projection_input,layer,expert_id,count,first))
        goto fault;
""" + after)
    call = "            if (!tb_pk_project(&packed_sp,"
    fn = _once(fn, call, "            if (half) q6hc_row=row;\n" + call)
    fn = _once(fn, "if (!tb_pk_drain(&packed_sp))",
               "if (!(half ? q6hc_close(&packed_sp,true,tb_pk_drain) : tb_pk_drain(&packed_sp)))")
    fn = _once(fn, "\n    tb_pk_drain(&packed_sp);", """
    if (half) (void)q6hc_close(&packed_sp,false,tb_pk_drain);
    else tb_pk_drain(&packed_sp);""")
    return data[:start] + """extern const struct tb_pk_input *q6hc_input;
extern unsigned q6hc_row;
extern bool q6hc_prepared(struct tb_pk_sp *,const struct tb_pk_input *,unsigned,unsigned,unsigned,unsigned);
extern bool q6hc_close(struct tb_pk_sp *,bool,bool (*)(struct tb_pk_sp *));
""" + fn + data[end:]


def apply(unit, data, *, plan):
    """Apply only after ordinary Q6D and the existing matrix lowering."""
    if plan is None:
        return data
    if (plan["schema"] != SCHEMA or plan["strip_zhash"] != resident.PIN or
            not plan["epochs"] or not any(plan["masks"]) or
            any(type(x) is not int or not 0 <= x <= 15 for x in plan["masks"])):
        raise ValueError("invalid Q6H control masks or strip")
    if unit.name == "native.c":
        return _native(data, plan["masks"])
    if unit.name == "tinybrain.c":
        return _core(data)
    if unit.name == "packed_kernels.c":
        return resident.consumer(data, strip_zhash=plan["strip_zhash"])
    return data


# rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
