"""Rank admitted router implementations at a closed projection boundary."""
from .issue_choice import choose_kernel_schedule


def price_table(prices, prompt):
    """Count totals per invocation. No automatic scaling or inferred prices."""
    if (not isinstance(prices, dict) or prices.get("kind") not in ("measured", "modeled")
            or not isinstance(prices.get("source"), str) or not prices["source"].strip()
            or not isinstance(prices.get("rows"), list)):
        return {}
    if prices["kind"] == "measured" and prices.get("prompt") != list(prompt):
        return {}
    table = {}
    for row in prices["rows"]:
        if not isinstance(row, dict):
            return {}
        key = row.get("tile"), row.get("layer")
        if any(type(i) is not int or i < 0 for i in key):
            return {}
        table[key] = row if key not in table else None
    return table


def _admitted(plan, tile, layer, rows):
    """Consume the checked adapter result, never a caller's capacity flag."""
    if (not isinstance(plan, dict) or plan.get("mode") != "validate" or
            plan.get("tile") != tile or not plan.get("workspace") or not plan.get("parts")):
        return False
    windows = [w for w in plan["windows"] if w["layer"] == layer]
    return (len(windows) == 1 and windows[0]["rows"] == rows and
            all(windows[0].get(k) for k in ("prior_release", "drain", "native_ready",
                "acquire", "native_last", "last_join", "last_use", "release", "before",
                "cache_boundaries")))


def choose_router(rows, price, *, certified, plan, tile, layer):
    """Compare one tile/layer. Both arms use the same native read and PI.

    All components are disjoint exposed Count ticks, summed over these rows.
    RSP includes its overlay load. Reload is the *extra* next projection cost
    relative to CPU at the same handoff. Rescore includes rejected attempts,
    fallback bills full CPU replays, and other covers residual hybrid work.
    """
    def cpu(reason):
        return dict(hybrid=False, reason=reason, cpu_ticks=None, hybrid_ticks=None)

    if type(rows) is not int or rows < 2:
        return cpu("no multi-row routing")
    if certified is not True:
        return cpu("missing certified kernel")
    if not _admitted(plan, tile, layer, rows):
        return cpu("missing joined workspace")
    if (not price or type(price.get("rows")) is not int or price["rows"] != rows or
            (price.get("tile"), price.get("layer")) != (tile, layer)):
        return cpu("missing matching price")
    other = ("pack", "cert", "rescore", "fallback", "close", "reload", "other")
    if any(type(price.get(k)) is not int or price[k] < 0 for k in ("cpu", "rsp", *other)):
        return cpu("unknown component")
    if "load_ticks" in price and (type(price["load_ticks"]) is not int
                                  or not 0 <= price["load_ticks"] <= price["rsp"]):
        return cpu("invalid nested load")
    baseline, hybrid = ("cpu", "native"), ("certified", "native")
    chosen, audit = choose_kernel_schedule({
        baseline: dict(kernel_ticks=price["cpu"], sd_ticks=0, pi_ticks=0, other_ticks=0),
        hybrid: dict(kernel_ticks=price["rsp"], sd_ticks=0, pi_ticks=0,
                     other_ticks=sum(price[k] for k in other)),
    }, baseline)
    return dict(hybrid=chosen == hybrid, reason="lower cost" if chosen == hybrid else "CPU wins or ties",
                cpu_ticks=audit[baseline]["total_ticks"], hybrid_ticks=audit[hybrid]["total_ticks"])
