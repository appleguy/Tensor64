"""Join fixed, admitted plan witnesses without erasing physical resources."""
from collections import defaultdict
from dataclasses import dataclass, replace
from .event_ir import Event, Graph, Lease
from .inventory import Quantity
from .joint_residency import FixedReservation, Resident
from .verify_schedule import Interval, verify_schedule
from .workload import ModelWorkload


@dataclass(frozen=True)
class Service:
    """A measured or modeled interval after a wave, including concurrent holds."""
    cost: Quantity
    resources: tuple


@dataclass(frozen=True)
class Interior:
    """One service on an existing local edge, independent of transport choices."""
    predecessor: str
    successor: str
    cost: Quantity | None
    resources: tuple = ("cpu",)


def _insert(events, clock, prices, op, cut, name):
    """Seed a feasible witness, retaining resource order only for this replay."""
    from graphlib import TopologicalSorter

    before, after = cut.predecessor, cut.successor
    by_id = {e.id: e for e in events}
    if (op in by_id or before not in by_id or after not in by_id
            or before not in by_id[after].prerequisites):
        raise ValueError("missing interior edge or duplicate service")
    target = by_id[after]
    by_id[after] = replace(target, prerequisites=(*target.prerequisites, op))
    paid = cut.cost is not None
    by_id[op] = Event(op, op, (before,), cut.resources if paid else (), name, op if paid else None)
    prices = dict(prices)
    if paid:
        prices[op] = cut.cost
    duration = {k: t.end-t.start for k, t in clock.items()}
    duration[op] = cut.cost.value if paid else 0
    # Insert ahead of claims starting at release. Concurrent transfers
    # keep running. No resource-order edges leak into the solver.
    release = clock[before].end
    deps = {k: set(e.prerequisites) for k, e in by_id.items()}
    previous = {}
    for k in sorted(by_id, key=lambda k: (release, 0) if k == op else (clock[k].start, 1)):
        if duration[k]:
            for resource in by_id[k].resources:
                if resource in previous:
                    deps[k].add(previous[resource])
                previous[resource] = k
    witness = {}
    for k in TopologicalSorter(deps).static_order():
        start = max((witness[p].end for p in deps[k]), default=0)
        if k != op:
            start = max(start, clock[k].start)
        witness[k] = Interval(start, start+duration[k])
    return tuple(by_id.values()), witness, prices


@dataclass(frozen=True)
class Cut:
    previous: str
    first_use: str
    admission: str
    done: str
    closed: bool


@dataclass(frozen=True)
class Joined:
    model: ModelWorkload
    witness: dict
    reservations: tuple
    cuts: dict
    markers: tuple
    streams: tuple
    after: dict
    sp_dma: dict

    def verify(self, witness):
        return verify_schedule(self.model.graph, self.model.event_prices, witness)


def classify_cuts(token, event_ids, *, ordering=(), covered_by=None):
    """Audit cut coverage without changing the witness or assigning service.

    Ordering and inclusive coverage are explicit adapter evidence. An
    unpriced cut without either declaration remains unknown. An inclusive
    owner may be spread across several priced events.
    """
    events = {event.id: event for event in token.model.graph.events}
    prices = token.model.event_prices
    candidates = tuple(event_ids)
    selected = set(candidates)
    ordering = set(ordering)
    covered_by = {} if covered_by is None else covered_by
    declared = ordering | covered_by.keys()
    if (len(selected) != len(candidates) or not selected <= events.keys()
            or not declared <= selected or ordering & covered_by.keys()):
        raise ValueError("invalid or overlapping cut declarations")

    def paid(event_id):
        event = events.get(event_id)
        price = prices.get(event_id)
        return event is not None and event.service_ref is not None and price is not None and price.value > 0

    result = {}
    for key in candidates:
        event = events[key]
        duration = token.witness[key].end - token.witness[key].start
        owners = ()
        if event.service_ref is not None:
            if not paid(key) or key in declared or duration != prices[key].value:
                raise ValueError(f"invalid direct service at {key}")
            status, owners = "paid", (key,)
        elif key in prices or duration != 0:
            raise ValueError(f"unbound cut duration at {key}")
        elif key in covered_by:
            owners = tuple(covered_by[key])
            if (not owners or len(set(owners)) != len(owners) or key in owners
                    or not all(paid(owner) for owner in owners)):
                raise ValueError(f"unbound inclusive service at {key}")
            status = "paid"
        else:
            status = "ordering" if key in ordering else "unknown"
        result[key] = dict(operation=event.operation, source=event.source, status=status,
                           owners=owners, evidence=tuple(sorted({prices[o].evidence_class for o in owners})))
    return result


def _carry_releases(streams, cuts):
    """Keep each acknowledged interval live through its wave's closing work.

    The local commit is the publication point. Only a drained boundary may
    hand ownership to the next plan, including its exact group-ready event.
    """
    releases = {}
    expected = None
    for i, (name, plan, _) in enumerate(streams):
        incoming = [Resident(r.space, r.band, r.address, r.prior_lease, r.prior_ready, r.range)
                    for r in plan.reservations if r.incoming]
        if expected is not None and (len(incoming) != len(expected)
                                     or set(incoming) != set(expected)):
            raise ValueError("incoming leases differ from preceding carry")
        expected = plan.next_carry
        for r in plan.reservations:
            if r.retained:
                releases[f"{i}/{r.id}"] = cuts[name].done
    return releases


def _order(reservations, clock, posts, *, carry=False):
    """Keep witness order on intersecting bytes, including partial aliases.

    Endpoints split each address space into atomic cells. One last owner
    per cell suffices, including when a smaller lease reuses a larger one.
    Independent waves share an immutable catalog. With explicit carry,
    consecutive reservations instead share the same checked physical bytes.
    """
    bounds = defaultdict(set)
    for r in reservations:
        bounds[r.space].update(r.range)
    rank = {s: {x: i for i, x in enumerate(sorted(points))} for s, points in bounds.items()}
    last, fixed, edges = {}, {}, defaultdict(dict)
    for r in sorted(reservations, key=lambda r: clock[r.acquire].start):
        if not carry and r.incoming != r.retained:
            raise ValueError("changing residency requires a handoff plan")
        lo, hi = (rank[r.space][x] for x in r.range)
        for i in range(lo, hi):
            key = r.space, i
            if r.incoming and not carry:
                owner = (r.band, r.address, r.prior_lease, r.prior_ready)
                if key in last or fixed.setdefault(key, owner) != owner:
                    raise ValueError("catalog rebound or overwritten")
                continue
            if key in fixed:
                raise ValueError("staging overwrites retained catalog")
            if key in last:
                prev = last[key]
                edges[r.acquire][prev.release] = None
                # Across cuts the CPU must also wait before preparing a destination.
                if prev.id.partition('/')[0] != r.id.partition('/')[0] and r.id in posts:
                    edges[posts[r.id]][prev.release] = None
            last[key] = r
    return edges


def _output_leases(outputs, after_events, events, *, kind="output", input_starts=None):
    """Keep linked copies and computed slices live through their actual last read."""
    reads, writes = defaultdict(list), defaultdict(list)
    reservations, leases = [], []
    for writer, band, result, local_reader, copy in outputs:
        # A fourth field names the prepared input group consuming an
        # in-place update. The preparer is its last reader.
        lo, hi, consumer = result[:3]
        update = len(result) == 4
        if len(result) not in (3, 4) or (update and (copy or not input_starts or result[3] not in input_starts)):
            raise ValueError("unknown in-place consumer")
        targets = (local_reader,) if local_reader else after_events[consumer]
        if (len(targets) != 1 or type(lo) is not int or type(hi) is not int or
                not 0 <= lo < hi or (copy and hi-lo != band.valid_bytes)):
            raise ValueError("invalid fixed copy output" if copy else "invalid fixed result slice")
        reader, = targets
        region = f"{writer}.{kind}"
        key = region + "@0"
        if update:
            reads[reader].append(key)
            writes[reader].append(key)
            reader = input_starts[result[3]]
        reservations.append(FixedReservation(key, band, "rdram", lo, hi-lo, (lo,hi), None, None,
                                             writer, writer, reader, False, False))
        leases.append(Lease(region, 0, writer, reader))
        writes[writer].append(key)
        reads[reader].append(key)
    return reservations, leases, [replace(e, reads=(*e.reads,*reads[e.id]),
                                          writes=(*e.writes,*writes[e.id]))
                                  if e.id in reads or e.id in writes else e for e in events]


def _input_leases(inputs, events, starts):
    """Reserve the object from the preparing write through the final consumer."""
    reads, writes = defaultdict(list), defaultdict(list)
    fixed, leases = [], []
    for group, users in inputs.items():
        first, band, (lo, hi) = users[0]
        producer = starts[group]
        last = users[-1][0]
        if not 0 <= lo < hi or any(span != (lo, hi) for _, _, span in users):
            raise ValueError("inconsistent prepared input extent")
        region = f"{first}.input"
        key = region + "@0"
        fixed.append(FixedReservation(key, band, "rdram", lo, hi-lo, (lo, hi), None, None,
                                      producer, producer, last, False, False))
        leases.append(Lease(region, 0, producer, last))
        writes[producer].append(key)
        for use, _, _ in users:
            reads[use].append(key)
    return fixed, leases, [replace(e, reads=(*e.reads, *reads[e.id]),
                                    writes=(*e.writes, *writes[e.id]))
                           if e.id in reads or e.id in writes else e for e in events]


def join(streams, *, after=None, advance=(), sp_dma=None, carry=False):
    """Join (unique name, checked PlanResult, prior admission name or None).

    after[name] lists (operation, Quantity, Service or None) in serial order.
    A Quantity alone denotes CPU service. An Interior entry instead
    splices a service into a wave and survives controller re-lowering.
    None marks ordering only. Default cuts drain. Explicit advance names
    permit one-cut lookahead on adjacent known resident PI waves, retaining
    consumer order. The caller owns guest capability and admission checks.
    With carry=True the plans form one sequence of state transitions.
    The first wave supplies initial state, then each must take exactly the
    preceding wave's next_carry. All such boundaries drain before reuse.
    """
    after = {} if after is None else after
    streams = tuple(streams)
    sp_dma = {} if sp_dma is None else sp_dma
    advance = set(advance)
    if carry and advance:
        raise ValueError("carry requires drained cuts")
    start = "token.start"
    events = [Event(start, "admission", (), (), "token")]
    clock = {start: Interval(0, 0)}
    prices, bindings, cuts, posts = {}, {}, {}, {}
    reservations, leases, markers = [], [], []
    outputs, scratch, after_events, inputs = [], [], defaultdict(list), defaultdict(list)
    preparations = {}
    previous = ticket = start
    resident = False
    at = 0
    for i, (name, p, owner) in enumerate(streams):
        if not name or name in cuts or (owner is not None and owner not in cuts):
            raise ValueError("duplicate wave or unavailable admission")
        if not p.graph.complete or not p.transfers:
            raise ValueError("requires a checked fixed wave")
        prefix = str(i) + "/"
        def local(key):
            return prefix + key
        ready = cuts[owner].done if owner is not None else start
        known = not p.traffic.sd_calls and all(t.mode == "cart_hit" for t in p.transfers)
        opened = name in advance
        if opened and not (resident and known):
            raise ValueError("cannot advance across a controller cut")
        roots = tuple(dict.fromkeys((ticket if opened else previous, ready)))
        used = set()
        consumers = {k for t in p.transfers for k in t.consumers}
        local_events, stamps, costs = p.graph.events, p.witness, p.event_prices
        span_ticks = p.result.makespan
        for op, cost in after.get(name, ()):
            if isinstance(cost, Interior):
                local_events, stamps, costs = _insert(local_events, stamps, costs, op, cost, name)
                after_events[op].append(local(op))
                span_ticks = max(t.end for t in stamps.values())
                if cost.cost is None:
                    markers.append(local(op))
        ids = {e.id for e in local_events}
        sources = defaultdict(list)
        by_request = {t.id: t for t in p.transfers}
        for t in p.transfers:
            for reader in t.consumers:
                sources[reader].append(t)
            if t.id + ".post" in ids:
                posts[local(t.ram)] = local(t.id + ".post")
        for e in local_events:
            # A single compute event can reduce several transport fragments.
            # Attribute one output lease to the writer, never one per input.
            key = local(e.id)
            binding = p.bindings.get(e.id)
            binding = binding if isinstance(binding, dict) else {}
            output, result = binding.get("fixed_output"), binding.get("fixed_result")
            payload = sp_dma.get(key)
            span = payload.get("fixed_scratch") if isinstance(payload, dict) else None
            if isinstance(payload, dict) and "fixed_input" in payload:
                group, lo, hi = payload["fixed_input"]
                op = payload.get("input_prepare")
                if preparations.setdefault(group, op) != op:
                    raise ValueError("inconsistent prepared input producer")
                tx, = sources[e.id]
                inputs[group].append((key, tx.band, (lo, hi)))
            if output is not None or result is not None or span is not None:
                if output is not None and result is not None:
                    raise ValueError("ambiguous fixed output")
                owners = sources[e.id]
                source = binding.get("result_source")
                if source is None and len(owners) == 1:
                    tx = owners[0]
                else:
                    tx = by_request.get(source)
                    if tx is None or (owners and tx not in owners):
                        raise ValueError("missing or unrelated result source")
                    if not owners:
                        # The caller keeps all other inputs in the workload DAG.
                        e = replace(e, prerequisites=tuple(dict.fromkeys((*e.prerequisites, *tx.consumers))))
                if span is not None:
                    lo, hi = span
                    scratch.append((key, tx.band, (lo, hi, e.id), key, False))
                if output is not None:
                    outputs.append((key, tx.band, output, None, True))
                if result is not None:
                    # A reduction may run inside the closing writer's USE,
                    # or after the packet has already been handed back.
                    target = local(result[2]) if result[2] in ids else None
                    # Identical terminal names can occur in independent waves.
                    # Prefer the owning wave's own drain before global lookup.
                    if target is None:
                        matches = [j for j, (op, _) in enumerate(after.get(name, ()))
                                   if op == result[2]]
                        if len(matches) == 1:
                            target = f"token.{i}.after.{matches[0]}"
                    outputs.append((key, tx.band, result, target, False))
            used.update(e.prerequisites)
            deps = tuple(map(local, e.prerequisites)) or roots
            if opened and (e.id in consumers or e.id == p.transfers[0].events["pi_join"]):
                deps += (previous,)
            if key in sp_dma:
                if "rsp" not in e.resources or "sp_dma" in e.resources:
                    raise ValueError("SP bundle requires an inclusive RSP event")
                e = replace(e, resources=(*e.resources, "sp_dma"))
            events.append(replace(e, id=key, prerequisites=deps, reads=tuple(map(local, e.reads)),
                                  writes=tuple(map(local, e.writes)), service_ref=key if e.service_ref else None))
            stamp = stamps[e.id]
            clock[key] = Interval(at + stamp.start, at + stamp.end)
            if e.service_ref:
                prices[key] = costs[e.id]
            if e.id in p.bindings:
                bindings[key] = (name, p.bindings[e.id])
        leases.extend(Lease(local(x.region), x.generation, local(x.acquire), local(x.release))
                      for x in p.graph.leases)
        reservations.extend(replace(r, id=local(r.id), acquire=local(r.acquire),
                                    ready=local(r.ready), release=local(r.release))
                            for r in p.reservations)
        ends = tuple(local(e.id) for e in local_events if e.id not in used)
        at += span_ticks
        done = f"token.{i}.drain"
        events.append(Event(done, "drain", ends, (), name))
        clock[done] = Interval(at, at)
        for j, (op, cost) in enumerate(after.get(name, ())):
            if isinstance(cost, Interior):
                continue
            key = f"token.{i}.after.{j}"
            after_events[op].append(key)
            resources = ("cpu",) if cost is not None else ()
            if isinstance(cost, Service):
                resources, cost = cost.resources, cost.cost
            if cost is None:
                markers.append(key)
            else:
                prices[key] = cost
            events.append(Event(key, op, (done,), resources, name, key if cost else None))
            end = at + (cost.value if cost else 0)
            clock[key] = Interval(at, end)
            done, at = key, end
        cuts[name] = Cut(previous, local(p.transfers[0].consumers[0]), ready, done, not opened)
        ticket = local(p.transfers[-1].events["ram_ready"])
        previous, resident = done, known
    if not cuts or advance - cuts.keys() or after.keys() - cuts.keys() or sp_dma.keys() - clock.keys():
        raise ValueError("unknown wave or empty stream")
    input_starts = {}
    for group, users in inputs.items():
        users.sort(key=lambda row: clock[row[0]].start)
        first = users[0][0]
        op = preparations[group]
        if op is None:
            input_starts[group] = first
        else:
            writers = after_events[op]
            if len(writers) != 1 or clock[writers[0]].end > clock[first].start:
                raise ValueError("missing, ambiguous or late input preparation")
            input_starts[group] = writers[0]
    fixed, output_leases, events = _output_leases(outputs, after_events, events, input_starts=input_starts)
    reservations.extend(fixed)
    leases.extend(output_leases)
    if scratch:
        fixed, local_leases, events = _output_leases(scratch, after_events, events, kind="scratch")
        reservations.extend(fixed)
        leases.extend(local_leases)
    if inputs:
        fixed, local_leases, events = _input_leases(inputs, events, input_starts)
        reservations.extend(fixed)
        leases.extend(local_leases)
    if carry:
        releases = _carry_releases(streams, cuts)
        reservations = [replace(r, release=releases[r.id]) if r.id in releases else r
                        for r in reservations]
        leases = [replace(x, release=releases[key])
                  if (key := f"{x.region}@{x.generation}") in releases else x for x in leases]
    edges = _order(reservations, clock, posts, carry=carry)
    graph = Graph(tuple(replace(e, prerequisites=tuple(dict.fromkeys((*e.prerequisites, *edges[e.id]))))
                        if e.id in edges else e for e in events), tuple(leases), complete=True)
    result = Joined(ModelWorkload(graph, prices, "token", bindings), clock, tuple(reservations),
                    cuts, tuple(markers), streams, after, sp_dma)
    if result.verify(clock) != at:
        raise ValueError("inconsistent wave makespans")
    return result


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
