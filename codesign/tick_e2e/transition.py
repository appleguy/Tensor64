"""Replay issue choices at a checked boundary between two consumer chunks."""

from .event_ir import Event, Graph
from .inventory import Quantity
from .workload import ModelWorkload


def replay(prices, *, identity, advance_sd=False, second_landing=False, advance_pi=False):
    """Start at prior PI restore, end at the next restore and prior release.

    Prices describe actual service stages in CP0 ticks. Include submit
    separately from SD service. A resident request omits both SD stages.
    The caller establishes availability of the selected extent, command
    credit and guarded cartridge destination before allowing early SD.
    The second landing must be independently granted and free at entry.
    """
    stages = {"final_use", "activation", "pi", "restore"}
    has_sd = "sd" in prices
    if has_sd:
        stages.update(("submit", "sd"))
    if prices.keys() != stages or any(
            not isinstance(price, Quantity) or price.unit != "cp0_tick"
            for price in prices.values()):
        raise ValueError("expected stage prices in CP0 ticks")
    if (advance_sd and not has_sd) or (advance_pi and not second_landing):
        raise ValueError("advance requires a transfer and an available landing")
    if advance_pi and has_sd and not advance_sd:
        raise ValueError("early PI requires an independently ready extent")

    def priced(name, resource, *deps):
        return Event(name, name, deps, (resource,), identity, name)

    entry = "prior_boot_restore"
    release = "prior_release"
    events = [Event(entry, entry, (), (), identity)]
    use_gate = "submit" if advance_sd else entry
    if advance_pi:
        # Explicit READY and PI issue precede the same CPU's next consumer.
        use_gate = "pi_issue"
    events.extend((
        priced("final_use", "consumer", use_gate),
        Event(release, release, ("final_use",), (), identity),
        priced("activation", "consumer", release),
    ))
    ready_at = "activation"
    if has_sd:
        events.extend((
            priced("submit", "cart_control", entry if advance_sd else "activation"),
            priced("sd", "sd", "submit"),
        ))
        ready_at = "sd"
    elif advance_pi:
        ready_at = entry
    pi_deps = (ready_at,) if advance_pi else tuple(dict.fromkeys((ready_at, "activation")))
    events.extend((
        Event("pi_issue", "pi_issue", pi_deps, (), identity),
        priced("pi", "pi", "pi_issue"),
        priced("restore", "cart_control", "pi", "activation"),
    ))
    result = ModelWorkload(Graph(tuple(events), complete=True), prices, identity, {}).replay()
    timeline = {row["event_id"]: row for row in result["timeline"]}
    boundary = timeline["activation"]["end"]
    result["exposed_ticks"] = {
        rail: max(0, timeline[rail]["end"] - max(boundary, timeline[rail]["start"]))
        for rail in ("sd", "pi") if rail in timeline
    }
    return result
