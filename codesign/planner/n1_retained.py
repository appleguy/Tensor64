"""Compile synchronous N1 expert fragments without importing the live host toolchain."""
from dataclasses import replace

from codesign.event_sim.pi_cuts import pi_cuts
from codesign.planner.n1_host_graph import marker, read_workload
from codesign.tick_e2e import joint_guest as jg, joint_residency as jr, model_description as md
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.joint_assembly import Assembly

PI_PAGE = 131072


def retained_read(image, source, size, base):
    """Bind exact expert fragments and compile both sides of a slot receipt."""
    identity = f"n1.retained.{source}"
    load = read_workload(identity, "expert", extent={"source": source, "bytes": size})
    spans = tuple(jr.CatalogSpan(f"{identity}.{i}", image, "expert", length, start)
                  for i, (start, length) in enumerate(pi_cuts(source, size, PI_PAGE)))
    ids = tuple(span.id for span in spans)
    grants = {
        "cart": jr.Grant(tuple((s.source, s.source+s.pi_bytes) for s in spans),
                         align=2, guard_before=0, guard_after=0),
        # Fragments share the outer guarded slot, with no padding between them.
        "rdram": jr.Grant(((base, base+size),), align=2, guard_before=0, guard_after=0),
    }
    cart = tuple(jr.Resident("cart", s, s.source, s.id+".image", identity+".image.ready")
                 for s in spans)
    requests = tuple(jr.Request(s.id, s, "known", ("use",), None, marker(1), marker(1))
                     for s in spans)
    policy = jr.Policy(mode="fixed", groups=(ids,),
                       keep=tuple((space, id) for space in grants for id in ids),
                       fixed_addresses=tuple(("rdram", s.id, base+s.source-source) for s in spans))
    wave = jg.Wave(load, requests, grants, cart, policy, frozenset(), {},
                   entry=md.GRAPH_ENTRY, boundary=md.GRAPH_BOUNDARY, known=("known",),
                   assembly=Assembly((ids,), retained=True))
    fill, fill_rows = jg.retained_assembly(wave)
    hit_wave = replace(wave, model=replace(load, identity=identity+".hit"),
                       carry=fill.next_carry)
    hit, hit_rows = jg.retained_assembly(hit_wave)
    # A replacement first retires the old publication. Its previously
    # drained reader has released all cursor fragments, so this cut has no
    # transport or users. The next admitted fill can then use the same slot.
    graph = Graph((Event(md.GRAPH_ENTRY, "entry", (), (), identity),
                   Event(md.GRAPH_BOUNDARY, "handback", (md.GRAPH_ENTRY,), (), identity)),
                  complete=True)
    retire = jr.plan_decision(graph, {}, (), grants, entry=md.GRAPH_ENTRY,
                              boundary=md.GRAPH_BOUNDARY, decision=identity+".retire",
                              known=(), carry=hit.next_carry,
                              policy=replace(policy, keep=tuple(("cart", id) for id in ids)))
    if (len(retire.evictions) != len(spans)
            or any(r.space == "rdram" for r in retire.next_carry)):
        raise ValueError("retained read did not release the whole predecessor")
    return wave, fill, fill_rows, hit, hit_rows, retire


def retained_table(image, ordered, experts, bases):
    actions, records, refs = {}, [], {}
    def action_array(rows):
        key = tuple(rows)
        return actions.setdefault(key, f"live_retained_actions_{len(actions)}")

    for source, size in ordered:
        layer, _ = experts.get(source, (-1, -1))
        if layer not in bases:
            continue
        base = bases[layer]
        _, fill, fill_rows, _, hit_rows, _ = retained_read(image, source, size, base)
        placed = {r.id: r for r in fill.reservations}
        fragments = ",".join(f"{{{t.band.source},{placed[t.ram].address-base},{t.band.pi_bytes}}}"
                             for t in fill.transfers)
        refs[source] = f"&live_retained[{len(records)}]"
        fill_name, hit_name = action_array(fill_rows), action_array(hit_rows)
        plans = ",".join(f"{{{base},{size},{name},sizeof({name})/sizeof(*{name})}}"
                         for name in (fill_name, hit_name))
        records.append(f"{{{len(fill.transfers)},{{{fragments}}},{plans}}}")
    text = [jg.array(name, rows) for rows, name in actions.items()]
    if records:
        text.append("static const struct live_retained live_retained[]={" +
                    ",\n".join(records) + "};")
    return text, refs


# Author · tensor64-lead and Sol · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
