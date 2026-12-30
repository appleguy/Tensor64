"""Bind the selected history, program and lifecycle to one linked reader."""

from dataclasses import asdict
from functools import partial
import json

from codesign.tick_e2e import joint_kv as kv
from codesign.tick_e2e import joint_kv_v6 as v6


def _write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2)
        stream.write("\n")
    return path


def resize_program(description, previous, strip, variant, *, q6_down=None):
    """Rebuild the page stream without reusing kernel timing or backing addresses."""
    import joint_imem_v8 as imem
    from linked_pages_v8 import q6_down_choice
    prior_down = q6_down_choice(previous, description)
    q6_down = prior_down if q6_down is None else q6_down
    pages = imem.images(strip, variant)
    program = imem.replay(imem.deployed_epochs(description), previous["q4s_mask"],
                          strip=strip, q4s=variant, q6_down=q6_down)
    if program["drains"] != previous["drains"]:
        raise ValueError("changed drain order")
    for before, visit in zip(previous["visits"], program["visits"], strict=True):
        changed_down = visit["role"] == "down_q6" and q6_down != prior_down
        ignored = {"id", "ticks"} if changed_down else {"ticks"}
        if any(before[k] != v for k,v in visit.items() if k not in ignored):
            raise ValueError("changed program sequence")
        page = visit["id"]
        visit.update(impl=page, pc=pages[page][1])
    if strip != "stock":
        program.update(strip_backing=strip)
    if strip == "scheduled":
        program.update(strip_zhash=imem.STRIP_ZHASH)
    if q6_down == "scheduled":
        program["q6_down_backing"] = q6_down
    if "v_kernel" in previous:
        program["v_kernel"] = imem.value_choice(previous)
    program.update(epochs=previous["epochs"], q4s_backing=variant,
                   q4s_zhash=imem.Q4S_ARTIFACTS[variant][1])
    return program


def rebind(source, description, link, out, *, head_strip=None, q4s=None):
    """Reprice the chosen implementations with the new ROM's sized IMEM sources."""
    import joint_imem_v8 as imem
    previous = imem.load(source, description)
    program = json.loads(source.read_text())
    program = program.get('program', program)
    strip = previous.strip_backing if head_strip is None else head_strip
    variant = previous.q4s_backing if q4s is None else q4s
    if strip == "auto":
        # The linked scout is authoritative. Never infer its size from a price.
        strip = imem.linked_strip(link.read_text(), q4s=variant)
    backing = imem.verify_symbols(link.read_text(), strip, q4s=variant)
    if variant != previous.q4s_backing:
        program = resize_program(description, program, strip, variant)
    elif strip != previous.strip_backing:
        from linked_pages_v8 import q6_down_choice
        # The retired image's visit costs and linked addresses are stale.
        fresh = imem.replay(imem.deployed_epochs(description), program["q4s_mask"],
                            strip=strip, q4s=variant, q6_down=q6_down_choice(program, description))
        for visit in fresh["visits"]:
            page = visit["id"]
            visit.update(impl=page, pc=imem.images(strip, variant)[page][1])
        program.update(fresh)
        program.pop("strip_backing", None)
        program.pop("strip_zhash", None)
        if strip == "stock-padded":
            program.update(strip_backing=strip)
        if strip == "scheduled":
            program.update(strip_backing=strip, strip_zhash=imem.STRIP_ZHASH)
    if previous.v_kernel == imem.V_FOLD:
        tables = [(int(t[0], 16), int(t[1], 16)) for line in link.read_text().splitlines()
                  if len(t := line.split()) == 4 and t[-1] == "tb_pk_value_parts"]
        if len(tables) != 1 or tables[0][1] != 1024:
            raise ValueError("missing sized V fold table in scout")
        addr = tables[0][0]
        if previous.v_fold_table not in (None, (addr, addr+1024)):
            raise ValueError("V fold table differs from selected grant")
        program["v_fold_table"] = [addr, addr+1024]
    program.update(binding_backings=backing, linked=link.name)
    for visit in program['visits']:
        visit['backing'] = int(backing[visit['id']][0], 16)
    path = _write(out/'linked-program.json', program)
    imem.load(path, description)
    return path


def _choose(nm, demand):
    # Preserve the public context limit even for short calibration prompts.
    if (demand['required'] != v6.CONTEXT or type(demand['budget']) is not int or
            any(type(n) is not int for pair in demand['choices'] for n in pair)):
        raise ValueError("mixed V6 requires the full context and integer history geometry")
    return kv.choose(v6.sites(), v6.candidates(nm, demand['choices']),
                     budget=demand['budget'], required=demand['required'])


def history(demand, link, out):
    selected = _choose(link.read_text(), demand)
    return _write(out/'history.json', dict(schema='tick-history-v1', demand=demand,
                                          selected=asdict(selected)))


def read_history(path):
    data = json.loads(path.read_text())
    if data['schema'] != 'tick-history-v1':
        raise ValueError('unknown history plan')
    row = data['selected']
    layout = kv.Layout(row['capacity'], tuple(row['bases']), tuple(map(tuple, row['envelopes'])))
    if len(layout.envelopes) != v6.LAYERS * v6.HEADS * 2:
        raise ValueError('missing history bindings')
    # Recompute from the two object extents. Check the resulting bindings again
    # against actual sized symbols after final link, outside of the provisional pass.
    lines = []
    for index, name in ((0, 'keys'), (v6.HEADS, 'values')):
        start, end = layout.envelopes[index]
        lines.append(f'{start:x} {end-start:x} b {name}')
    if _choose('\n'.join(lines), data['demand']) != layout:
        raise ValueError('history plan and selected bases differ')
    return layout


def bind(args):
    transforms, checks = [], []
    if args.history_plan:
        layout = read_history(args.history_plan)
        def lower(unit, text):
            return v6.render(text, layout) if unit.name == 'tinybrain.c' else text
        transforms.append(lower)
        checks.append(partial(v6.verify_link, layout))
    if args.lifecycle:
        import joint_lifecycle as lifecycle
        life = lifecycle.select(args.lifecycle, model_description=args.model_description,
                                whole_schedule=args.whole_schedule, mixed_issue_plan=args.mixed_issue_plan)
        transforms.append(partial(lifecycle.apply, plan=life))
        checks.append(partial(lifecycle.verify_link, plan=life))
    return tuple(transforms), tuple(checks)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
