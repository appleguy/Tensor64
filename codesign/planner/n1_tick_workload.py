"""Adapt a live-route N1 Plan and its existing calibrated operations to Tick."""
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.workload import ModelWorkload

if __package__:
    from . import tick as n1_tick
else:
    import tick as n1_tick


def simulate(plan, *, identity, resource_attribution=False):
    model = adapt(plan, identity=identity)
    return model.replay(resource_attribution=resource_attribution)


def adapt(plan, *, identity):
    machine, tasks = n1_tick.tasks(plan)
    events = []
    prices = {}
    bindings = {}
    for task in tasks:
        if task.ready_tick:
            raise ValueError("N1 task has an external readiness constraint")
        resource, = task.resources
        ticks = round(task.ticks * 3 / 64)  # nanoseconds to the 46.875 MHz Count clock
        size = None
        operation = {"cpu": "cpu_work", "rsp": "rsp_work", "cart": "pi_gap"}[resource]
        if task.name.startswith("b"):
            move = int(task.name[1:])
            _, _, load_index, size_bytes = machine.bus[move]
            load = plan.loads[load_index]
            operation = "pi_transfer"
            size = Quantity(size_bytes, "byte", "bound_manifest", identity)
            bindings[task.name] = {
                "load": load_index, "object": load.obj, "token": load.token,
                "step": load.step, "ram_base": load.addr,
                "backing_fragments": load.cards,
            }
        events.append(Event(task.name, operation, task.depends_on, task.resources,
                            identity, operation, size))
        prices[task.name] = Quantity(ticks, "cp0_tick", "n1_calibrated_model", identity)
    return ModelWorkload(Graph(tuple(events), complete=True), prices, identity, bindings)


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
