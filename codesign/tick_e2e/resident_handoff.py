"""Issue across an adjacent resident boundary, preserving ordered release and join."""
from collections import defaultdict
from dataclasses import replace

from . import token_boundaries, token_cpsat, whole_token


def bind(token, names, *, active=None):
    """Return switches over prepublished sources, and an eager controller witness.

    The model adapter supplies the transitions its controller can express.
    Opening a cut moves only the next issue. The previous consumer, its
    drain and its after-work remain prerequisites of the next join and use.
    """
    names = frozenset(names)
    active = names if active is None else frozenset(active)
    if not active <= names or any(not c.closed for c in token.cuts.values()):
        raise ValueError("invalid resident boundary selection")
    if not names:
        return token,()
    opened = whole_token.join(token.streams,after=token.after,sp_dma=token.sp_dma,advance=names)
    added = defaultdict(list)
    switches = []
    cpu = {e.id for e in opened.model.graph.events
           if "cpu" in e.resources and opened.witness[e.id].start < opened.witness[e.id].end}
    for i,(name,p,_) in enumerate(token.streams):
        if name not in names:
            continue
        prior = token.streams[i-1][1]
        last,first = prior.transfers[-1],p.transfers[0]
        current, = (r for r in prior.reservations if r.id == last.ram)
        target, = (r for r in p.reservations if r.id == first.ram)
        source, = (r for r in p.reservations if r.id == first.cart)
        if (not source.incoming or not source.retained or
                current.range[0] < target.range[1] and target.range[0] < current.range[1]):
            raise ValueError("premature reuse or unpublished source")
        cut = token.cuts[name]
        if cut.admission == cut.previous:
            raise ValueError("cannot issue ahead of admission")
        post, issue = f"{i}/{first.id}.post", f"{i}/{first.events['pi_issue']}"
        use = f"{i-1}/{last.consumers[-1]}"
        serial = tuple((cut.previous, f"{i}/{e.id}") for e in p.graph.events if not e.prerequisites)
        # Launch may move in front of CPU retirement, never in front of
        # another submission. Serial issue remains behind the entire cut.
        prior_name = token.streams[i-1][0]
        retire = tuple(k for j in range(len(token.after.get(prior_name, ())))
                       if (k := f"token.{i-1}.after.{j}") in cpu)
        move = (post, *retire) if retire and post in cpu else ()
        switch = token_cpsat.Switch(("handoff", name),serial,((post,use),),
                                    name in active,((post,issue),), move)
        switches.append(switch)
        for a,b in switch.early if switch.initial else switch.serial:
            added[b].append(a)
    graph = opened.model.graph
    events = tuple(replace(e,prerequisites=tuple(dict.fromkeys((*e.prerequisites,*added[e.id]))))
                   if e.id in added else e for e in graph.events)
    cuts = {k:replace(v,closed=k not in active) for k,v in opened.cuts.items()}
    result = replace(opened,model=replace(opened.model,graph=replace(graph,events=events)),cuts=cuts)
    # The existing witness fixes service order. The imposed launch edges
    # require a new earliest replay, including the cost of submitting PI.
    eager = {}
    token_boundaries._floor(result,fixed=True,stamps=eager,moves=switches)
    for s in switches:
        for post,issue in s.launch:
            if eager[post].end != eager[issue].start:
                raise ValueError("automatic resident PI launch delayed")
    return replace(result,witness=eager),tuple(switches)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
