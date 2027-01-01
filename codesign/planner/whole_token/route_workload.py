"""Expand recorded route choices against a described layer pattern."""


def expand_routes(description):
    """Replace named route slots with the selected physical packets.

    The catalog contains one entry per layer. Each expert is a list of
    physical groups, each group contains packets in physical read order.
    Stage positions, routing gates and non-expert work live in the ordinary
    stages list. A separate pool, if present, supplies fitted use rates.
    """
    if "route_layers" not in description:
        return description
    catalog = description["route_layers"]
    routes = description["routes"]
    guesses = description.get("route_guesses")
    if guesses is not None and set(guesses) != set(routes):
        raise ValueError("route guesses must cover the same layers as routes")
    stages = []
    for stage in description["stages"]:
        if "route_layer" not in stage:
            stages.append(stage)
            continue
        if stage["blocks"]:
            raise ValueError("routed stage already has materialized packets")
        layer = stage["route_layer"]
        experts, selected = catalog[layer], routes[layer]
        if len(set(selected)) != len(selected):
            raise ValueError(f"duplicate expert in route for layer {layer}")
        early = guesses[layer] if guesses is not None else []
        expert_ids = experts if isinstance(experts, dict) else range(len(experts))
        if len(early) > description.get("guess_depth", 2) or len(set(early)) != len(early) or any(e not in expert_ids for e in early):
            raise ValueError(f"invalid queued expert guesses for layer {layer}")
        fence = stage.get("guess_after")
        if early and not fence:
            raise ValueError(f"early guesses need a producer fence for layer {layer}")
        first = [expert for expert in early if expert in selected]
        order = first + [expert for expert in selected if expert not in first]
        blocks = []
        for expert in order:
            for group in experts[expert]:
                for index, packet in enumerate(group):
                    # A new physical group cannot join the previous group.
                    normalized = dict(packet)
                    if expert in first:
                        normalized["prefetch_after"] = fence
                    if index == 0:
                        normalized["joins"] = False
                    blocks.append(normalized)
        stages.append(dict(stage, blocks=blocks))
    result = dict(description, stages=stages)
    result.pop("route_layers")
    result.pop("routes")
    result.pop("route_guesses", None)
    return result
