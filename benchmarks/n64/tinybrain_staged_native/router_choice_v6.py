"""Select CPU or certified routing at each admitted prefill tile and layer."""
from pathlib import Path

from codesign.tick_e2e.router_choice import choose_router, price_table
from joint_prompt_v8 import Workload
from router_workspace_v6 import plan_router_workspace
from v6_tile_geometry import ACTIVE_TILE_CAPACITY, planned_cut, tile_capacity


def default_workload():
    """Use the default decoder's prompt unless a bound workload overrides it."""
    source = Path(__file__).with_name("native.c").read_text()
    literal = source.split("static const int prompt[]={", 1)[1].split("};", 1)[0]
    return Workload("b18", tuple(map(int, literal.strip().rstrip(",").split(","))), 3)


def _tiles(split, n):
    limit = tile_capacity()
    cut = planned_cut(split, n)
    if cut:
        return cut[1], n-cut[1]
    if 0 < n <= limit and not split.get("active_demand"):
        return n,
    if limit < n <= ACTIVE_TILE_CAPACITY*limit and split.get("active_demand") is True:
        return limit, n-limit
    raise ValueError("prompt does not match the admitted tile schedule")


def _planned_symbols(linked, landing):
    """Model only the .set hp_second alias emitted inside the same sized arena."""
    from joint_precision_v8 import ALIGNMENT, ARENA, CAPACITY, EXTENT, LANDING
    if landing is None or ARENA not in linked or LANDING not in linked:
        return linked
    base, end = linked[ARENA]
    if (end-base != EXTENT or base % ALIGNMENT or (base ^ (end-1)) >> 20
            or not 0x80000400 <= base < end <= 0x80800000):
        raise ValueError("invalid sized router landing arena")
    for start, stop in (linked[LANDING], landing):
        if not (base <= start < stop <= end and start % 64 == 0 and stop-start == CAPACITY):
            raise ValueError("router landing outside sized arena")
    return {**linked, LANDING:tuple(landing)}


def select_router(whole, split, linked, *, grant, layout, memory, cold, workload, prices,
                  certified, waves=None, planned_landing=None):
    """Emit prefill masks only. The guest must check tile start, count and drain.

    Warm O requires a positive prior fill, PI restore and joined O release in
    the running guest. Static selection never publishes or invents residency.
    The cold and warm paths must both end with a cleared low IMEM tag.
    Caller certification covers the linked image and exact rescore/fallback.
    The next projection is charged only for any extra reload versus CPU.
    """
    linked = _planned_symbols(linked, planned_landing)
    sizes = _tiles(split, len(workload.prompt))
    layers = len(cold["borrow"])
    if not layers or [r["layer"] for r in cold["borrow"]] != list(range(layers)):
        raise ValueError("invalid layer coverage")
    table = price_table(prices, workload.prompt)
    tiles = []
    start = 0
    for tile, size in enumerate(sizes):
        # The final layer mixes only the prediction row. An earlier tile
        # populates its KV state but never enters the router at that layer.
        counts = [size]*(layers-1) + [int(tile == len(sizes)-1)]
        plan = plan_router_workspace(whole, split, linked, grant=grant, layout=layout,
                                     memory=memory, cold=cold, prefill=counts,
                                     tile=tile, waves=waves)
        choices = []
        mask = 0
        for layer, rows in enumerate(counts):
            result = choose_router(rows, table.get((tile, layer)), certified=certified,
                                   plan=plan, tile=tile, layer=layer)
            if result["hybrid"]:
                mask |= 1 << layer
            choices.append(dict(layer=layer, rows=rows, **result))
        tiles.append(dict(tile=tile, start=start, rows=size, mask=mask,
                          layers=choices, workspace=plan))
        start += size
    attribution = {k: prices[k] for k in ("kind", "source", "scenario")
                   if isinstance(prices, dict) and k in prices}
    return dict(tiles=tiles, decode="cpu", prices=attribution)
