"""Bind common action dimensions and keep V8 reader geometry in its adapter."""

from dataclasses import dataclass
import re

from resident_frequency_build import edit


@dataclass(frozen=True)
class Shape:
    requests: int
    carts: int
    rams: int


def shape(rows):
    uses = [request for request, op, _, _ in rows if op == "USE"]
    if not uses or uses != list(range(len(uses))) or len(uses) > 65535:
        raise ValueError("action stream needs a complete ordered request domain")
    if any(not (0 <= req < len(uses) and 0 <= cart < 255 and 0 <= ram < 255)
           for req, _, cart, ram in rows):
        raise ValueError("action exceeds its request or slot domain")
    return Shape(len(uses), 1 + max(row[2] for row in rows), 1 + max(row[3] for row in rows))


TABLE = re.compile(r"static const struct jg_action (\w+)\[\]\s*=\s*\{(.*?)\n\};", re.S)
ROW = re.compile(r"\s*\{(\d+), JG_(\w+), (\d+), (\d+), 0\},\s*")


def action_tables(source):
    """Read the stable rows emitted by joint_guest.array without changing their order."""
    tables = {}
    for name, body in TABLE.findall(source):
        if name in tables:
            raise ValueError(f"duplicate action array {name}")
        rows = []
        for line in body.strip().splitlines():
            match = ROW.fullmatch(line)
            if match is None:
                raise ValueError(f"invalid row in {name}: {line}")
            req, op, cart, ram = match.groups()
            rows.append((int(req), op, int(cart), int(ram)))
        tables[name] = rows
    return tables


def bind_v8(unit, source):
    """Materialize selected table domains against the ordinary V8 adapter."""
    if unit.name != "native.c":
        return source

    tables = action_tables(source)
    # jc_* are standalone carry transitions, outside the ordered I/O cursor.
    bounds = {name: shape(rows) for name, rows in tables.items()
              if name.startswith(("jg_","jf_"))}
    groups = {
        "jg_head_one": ("HP_COUNT", 1, 1),
        "jg_head_two": ("HP_COUNT", 1, 2),
        "jg_gate": ("V8X_BANDS", 1, 1),
        "jg_down_q4": ("DOWN_COUNT", 1, 1),
        "jg_down_half": ("DOWN_COUNT", 1, 1),
    }
    pages = "jg_gate_control" in bounds or "jg_gate_early" in bounds
    if pages:
        for arm in ("control","early"):
            groups["jg_gate_"+arm] = ("V8X_BANDS", 2, 1)
    fill = "jf_gate" in bounds
    if fill:
        for name in ("gate","down_q4","down_half"):
            groups["jf_"+name] = ("V8X_BANDS" if name=="gate" else "DOWN_COUNT", None, 1)

    checks = []
    for name, (manifest_count, carts, max_rams) in groups.items():
        domain = bounds[name]
        if ((carts is not None and domain.carts!=carts) or
                (carts is None and domain.carts!=domain.requests) or domain.rams>max_rams):
            raise ValueError(f"{name} exceeds or disagrees with the V8 reader capability")
        checks.append(f'_Static_assert({manifest_count}=={domain.requests}, "{name} request shape");')
        # Legacy downstream transforms have already selected the callback.
        # Replace the static dimensions at the ordinary action admission call.
        begin = re.compile(r"(jv_begin\(\w+,"+name+r",JV_LEN\("+name+r"\),)"
                           + manifest_count + rf",{max_rams}(?=[,)])")
        source = begin.sub(lambda match: match[1]+f"{domain.requests},{domain.rams}", source)

    active = [bounds[name] for name in groups]
    cart_count = max(d.carts for d in active)
    if pages:
        if bounds["jg_gate_control"]!=bounds["jg_gate_early"]:
            raise ValueError("V8 page arms use different dimensions")
        page = bounds["jg_gate_early"]
        source = edit(source, "jv_begin(JV_GATE,rows,len,V8X_BANDS,1);",
                      f"jv_begin(JV_GATE,rows,len,{page.requests},{page.rams});")
        source = edit(source, "jv.cursor.carts=2;", f"jv.cursor.carts={page.carts};")
    if fill:
        # Fill selects a stream at the observed route. Both streams have
        # the same manifest count; distinct leased slots are the fill domain.
        shapes = [bounds[name] for name in ("jf_gate","jf_down_q4","jf_down_half")]
        if shapes[1]!=shapes[2]:
            raise ValueError("V8 down fill arms use different dimensions")
        source = edit(source, "unsigned carts=fill ? requests : 1;",
                      f"unsigned carts=fill ? (kind==JV_GATE ? {shapes[0].carts} : "
                      f"{shapes[1].carts}) : {bounds['jg_gate'].carts};")

    if "jva_actions[" in source:
        roles = ("q","k","v","o")
        ram_pairs = []
        for role in roles:
            pair = [bounds[f"jg_{role}_{arm}"] for arm in ("serial","early")]
            if pair[0].requests!=pair[1].requests or any(d.carts!=1 or d.rams>2 for d in pair):
                raise ValueError(f"{role} actions exceed or disagree with the V8 attention binding")
            active.extend(pair)
            ram_pairs.append("{"+",".join(str(d.rams) for d in pair)+"}")
        # Project_matrix still supplies the live manifest row count.
        # Match it to the emitted matrix role before giving it the cursor.
        n = ",".join(str(bounds[f"jg_{role}_early"].requests) for role in roles)
        rams = ",".join(ram_pairs)
        marker = "    jv_begin(JV_ATTN,plan->rows,plan->length,requests,2);"
        source = edit(source, marker, f"""    static const uint16_t jva_requests[]={{{n}}};
    static const uint8_t jva_rams[][2]={{{rams}}};
    if (requests!=jva_requests[role]) v8c_retain(&controller,232);
    jv_begin(JV_ATTN,plan->rows,plan->length,jva_requests[role],jva_rams[role][mode]);""")

    source, ncart = re.subn(r"struct jg_cart cart\[\w+\];",
                            f"struct jg_cart cart[{cart_count}];", source, count=1)
    source, nram = re.subn(r"struct jg_ram ram\[\w+\];",
                           f"struct jg_ram ram[{max(d.rams for d in active)}];", source, count=1)
    if ncart!=1 or nram!=1:
        raise ValueError("missing ordinary guest cursor storage")
    return edit(source, "static void report_ops(", "\n".join(checks)+"\nstatic void report_ops(")


# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
