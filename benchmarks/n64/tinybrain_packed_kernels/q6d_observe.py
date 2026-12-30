"""Opt-in b18 Q6H pair. Apply last to the ordinary observed Q6D lowering.

Use functools.partial(apply, hot=...) on each unit, independently of OP6.
Verify each final link against its own regenerated program. The caller keeps
the ordinary image, router, placement and receipt checks.
"""
from pathlib import Path
import re

import q6d_resident as resident

HERE = Path(__file__).resolve().parent
LAYERS = (0, 3, 6, 9, 10, 11)
CHOICE = 0x51364800
_once = resident._once


def _observer(hot):
    text = (HERE / "q6d_observe.inc").read_text()
    text = _once(text, "Q6H_WORD", f"0x{CHOICE + hot:08x}u")
    return _once(text, "Q6H_LAYERS", ",".join(map(str, LAYERS)))


def _native(data, hot):
    if "jip_page[]={8,8,8,8,8,8,4,3};" not in data or ",OP6," in data:
        raise ValueError("Q6H needs independent ordinary Q4W/Q6D dispatch")
    # Leave the V LUT at its fixed color. The two const tables keep their
    # order and bytes but follow the LUT, instead of consuming its headroom.
    for name in ("jvt_head_keys", "jg_head_two"):
        data = _once(data, f" {name}[]",
                     f' {name}[] __attribute__((section(".data.q6h_{name}")))')
    entry = "static bool jip_project("
    data = _once(data, entry, (HERE/"q6d_resident.h").read_text() + "\n" +
                 _observer(hot) + "\n" + entry)
    data = _once(data, "bool ok=page==3u ? tb_pk_project_q6_down(",
                 "bool ok=page==3u ? q6h_project(")
    return _once(data, "        jpa_report(end);",
                 "        jpa_report(end);\n        q6h_report(end);")


def _core(data):
    start = data.index("static int project_matrix(")
    end = data.index("\n}", start) + 2
    fn = data[start:end]
    entry = "    /* Prepare Q"
    fn = _once(fn, entry, """    if (half && !q6h_open(&packed_sp,projection_input,layer,count,first)) goto fault;
""" + entry)
    fn = _once(fn, "    if (first==count) return 0;",
               "    if (half) q6h_prepared();\n    if (first==count) return 0;")
    call = "            if (!tb_pk_project(&packed_sp,"
    fn = _once(fn, call, "            if (half) q6h_row=row;\n" + call)
    fn = _once(fn, "if (!tb_pk_drain(&packed_sp)) {",
               "if (!(half ? q6h_close(&packed_sp,true,tb_pk_drain) : tb_pk_drain(&packed_sp))) {")
    fn = _once(fn, "\n    tb_pk_drain(&packed_sp);", """
    if (half) (void)q6h_close(&packed_sp,false,tb_pk_drain);
    else tb_pk_drain(&packed_sp);""")
    return data[:start] + """extern unsigned q6h_row;
extern bool q6h_open(struct tb_pk_sp *,struct tb_pk_input *,unsigned,unsigned,unsigned);
extern void q6h_prepared(void);
extern bool q6h_close(struct tb_pk_sp *,bool,bool (*)(struct tb_pk_sp *));
""" + fn + data[end:]


def _kernel(data):
    donor = (HERE / "q6_down.inc").read_text()
    s = resident.consumer(donor, strip_zhash=resident.PIN)
    # Count successful activation transfers and actual kicks, not visits
    # inferred from the shape. No partial counters are reported on failure.
    for anchor, ordinary, resident_step in (
            ("SP_DMEM[CONFIG / 4] = PhysicalAddr(src);", "++q6h_dma;", "if (!warm) ++q6h_dma;"),
            ("SP_WSTATUS_CLEAR_SIG0 | SP_WSTATUS_CLEAR_SIG1;", "++q6h_kicks;", "++q6h_kicks;")):
        first, second, rest = s.split(anchor)
        s = first + anchor + "\n        " + ordinary + second + anchor + "\n        " + resident_step + rest
    tail = "Q6D_FOLD(q6d_fold(input, 1, 4, 8, packet, out));"
    if s.count(tail) != 2:
        raise ValueError("missing final fold")
    s = s.replace(tail, """unsigned last=q6h_timing ? pk_count() : 0;
    """ + tail + """
    if (q6h_timing) q6h_tail+=pk_count()-last;""")
    return _once(data, donor, """extern unsigned q6h_dma,q6h_kicks,q6h_tail;
extern bool q6h_timing;
""" + s)


def apply(unit, data, *, hot):
    if type(hot) is not bool:
        raise TypeError("select hot=False or hot=True")
    if unit.name == "native.c":
        return _native(data, hot)
    if unit.name == "tinybrain.c":
        return _core(data)
    if unit.name == "packed_kernels.c":
        return _kernel(data)
    return data


def verify(*, program, description, nm, live=(), control=False):
    """Return the actual 24 epoch offers. Supply nm -S, not a sizing link."""
    from joint_imem_v8 import deployed_epochs, verify_symbols
    from linked_pages_v8 import q6_down_choice
    from q6d_offer import offer

    syms = {w[3]: (int(w[0], 16), int(w[1], 16))
            for line in nm.splitlines() if len(w := line.split()) == 4}
    if not control and syms.get("q6h_choice", (None, None))[1] != 4:
        raise ValueError("expected Q6H link, not the ordinary reference")
    backing = verify_symbols(nm, "scheduled", "qw")
    if (backing != {k: tuple(v) for k, v in program["binding_backings"].items()}
            or q6_down_choice(program, description) != "scheduled"
            or program["q4s_mask"] != 63):
        raise ValueError("stale Q6H image binding")
    if (syms["tb_pk_value_parts"] != (0x8009e000, 1024) or
            tuple(program["v_fold_table"]) != (0x8009e000, 0x8009e400)):
        raise ValueError("V placement changed")
    start, size = syms["projection_input"]
    raw, length = syms["strip_raw"]
    if (size != 32*1680 or length != 2496 or start % 16 or raw % 16 or
            min(start, raw) < 0x80000000 or max(start+size, raw+length) > 0x80800000 or
            (start < raw+length and raw < start+size)):
        raise ValueError("invalid input or raw lease")
    epochs = list(deployed_epochs(description))
    roles = [x for x in description["expert_layers"] if x["group"] == "HALF"]
    if (epochs != [tuple(map(tuple, seq)) for seq in program["epochs"]] or
            tuple(x["layer"] for x in roles) != LAYERS or description["top_k"] != 4):
        raise ValueError("not the b18 epoch schedule")
    selected = [i for i, e in enumerate(epochs) if e == (("down_q6", 12),)]
    grants = {}
    live = tuple(live)
    for index, (epoch, expert) in enumerate(zip(selected, (r for r in roles for _ in range(4)),
                                                strict=True), 1):
        visits = [v for v in program["visits"] if v["epoch"] == epoch]
        grant = offer(program=program, role=expert["roles"]["down"], visits=visits,
                      activation_phys=start-0x80000000, fanout=1, generation=index,
                      epoch=index, live=live)
        if grant is None:
            raise ValueError(f"no Q6H lease for epoch {epoch}")
        grants[epoch] = grant
    return grants


FIELDS = "i l hot n calls fall reuse dma bytes kicks prep work tail drain wall".split()


def validate(lines, *, end, hot, tag="TBDS"):
    """Check successful, complete warm rows within a validated guest receipt."""
    if type(hot) is not bool or not 2 <= end <= 5:
        raise ValueError("invalid Q6H arm or phase end")
    pattern = re.escape(tag) + ",Q6H," + ",".join(k+r"=([0-9]{1,10})" for k in FIELDS)
    rows = []
    for line in lines:
        if ",Q6H," not in line:
            continue
        match = re.fullmatch(pattern, line.rstrip("\r\n"))
        if not match:
            raise ValueError("malformed Q6H")
        values = tuple(map(int, match.groups()))
        phase, layer = divmod(len(rows), len(LAYERS))
        dma = 8 if hot else 96
        if values[:10] != (phase+2, LAYERS[layer], int(hot), 4, 48, 0,
                           44 if hot else 0, dma, dma*288, 96):
            raise ValueError("wrong Q6H order, eligibility or work")
        prep, work, tail, drain, wall = values[10:]
        if not (min(values[10:]) > 0 and tail <= work and
                prep + work + drain <= wall <= 0xffffffff):
            raise ValueError("invalid Q6H elapsed Count")
        rows.append(dict(zip(FIELDS, values)))
    if len(rows) != (end-2)*len(LAYERS):
        raise ValueError("incomplete Q6H phases")
    return rows


# rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
