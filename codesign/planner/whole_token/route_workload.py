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
        blocks = []
        for expert in selected:
            for group in experts[expert]:
                for index, packet in enumerate(group):
                    # A new physical group cannot join the previous group.
                    normalized = dict(packet)
                    if index == 0:
                        normalized["joins"] = False
                    blocks.append(normalized)
        stages.append(dict(stage, blocks=blocks))
    result = dict(description, stages=stages)
    result.pop("route_layers")
    result.pop("routes")
    return result
