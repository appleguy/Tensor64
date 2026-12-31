"""Find adjacent PI commands that may share a start in a checked replay."""


def adjacent_pairs(transfers, landings, *, max_bytes, ready, price_class):
    """Yield nonoverlapping pairs with common readiness and one landing.

    A card-fed packet is eligible only when the caller certifies both source
    slices ready at the first issue. Transfer records stay in issue order.
    """
    landings = tuple(landings)
    previous = None
    for current in transfers:
        if previous is not None:
            a,b = previous,current
            size = a["bytes"] + b["bytes"]
            if (size <= max_bytes and a["source"]+a["bytes"] == b["source"]
                    and a["to"]+a["bytes"] == b["to"]
                    and any(lo <= a["to"] and b["to"]+b["bytes"] <= hi for lo,hi in landings)
                    and price_class(a) == price_class(b)
                    and ready(a,b)):
                yield a,b
                previous = None
                continue
        previous = current
