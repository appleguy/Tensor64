"""Price a certified prefill route from matched CPU and RSP receipts."""
from fractions import Fraction


def layer_prices(control, active):
    """Express one eligible layer as fixed costs and per-attempt row costs."""
    if control["mode"] != 0 or active["mode"] != 1 or control["l"] != active["l"]:
        raise ValueError("expected matched CPU and active layers")
    n = active["n"]
    if n <= 1 or n != control["n"] or active["accept"] + active["reject"] != n:
        raise ValueError("expected a matched accelerated prefill batch")
    return dict(layer=active["l"], rows=n, pack_ticks=active["pack"],
                cert_ticks=active["cert"], load_ticks=active["load_ticks"],
                close_ticks=active["close"],
                rsp_row_ticks=Fraction(active["rsp"] - active["load_ticks"], n),
                rescore_row_ticks=Fraction(active["rescore"], n),
                fallback_row_ticks=Fraction(active["cpu"], active["reject"]) if active["reject"] else None,
                cpu_row_ticks=Fraction(control["cpu"], n), observed_fallbacks=active["reject"])


def estimate(price, rows, *, fallback_limit, fallback_row_ticks, overhead_ticks=0):
    """Compare at known row count and a caller-supplied fallback scenario."""
    if not 0 <= fallback_limit <= rows or rows <= 0 or min(fallback_row_ticks, overhead_ticks) < 0:
        raise ValueError("invalid prefill price inputs")
    fixed = sum(price[k] for k in ("pack_ticks", "cert_ticks", "load_ticks", "close_ticks"))
    active = (fixed + overhead_ticks + rows * (price["rsp_row_ticks"] + price["rescore_row_ticks"])
              + fallback_limit * fallback_row_ticks)
    cpu = rows * price["cpu_row_ticks"]
    return dict(cpu_runtime=cpu, active_runtime=active,
                choice="active" if rows > 1 and active < cpu else "cpu")


def selector_row(price, tile, rows, *, fallback_limit, fallback_row_ticks,
                 reload_ticks, overhead_ticks):
    """Emit CP0 costs for one known router occurrence, rounding active up."""
    from math import ceil, floor

    estimate(price, rows, fallback_limit=fallback_limit, fallback_row_ticks=fallback_row_ticks,
             overhead_ticks=overhead_ticks)
    if reload_ticks < 0:
        raise ValueError("negative incremental projection restore")
    return dict(tile=tile, layer=price["layer"], rows=rows,
                cpu=floor(rows * price["cpu_row_ticks"]), pack=price["pack_ticks"],
                cert=price["cert_ticks"], rsp=ceil(rows * price["rsp_row_ticks"]) + price["load_ticks"],
                load_ticks=price["load_ticks"], rescore=ceil(rows * price["rescore_row_ticks"]),
                fallback=ceil(fallback_limit * fallback_row_ticks), close=price["close_ticks"],
                reload=reload_ticks, other=overhead_ticks)
