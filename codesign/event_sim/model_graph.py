"""Inspect graph connectivity without executing layers or assuming hardware costs.

One node per call, not per layer. Edges retain output ports and input slots,
including repeated inputs. Expand a block only in the appropriate cost model.
"""
import json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tensor_inputs(value, path=()):
    if isinstance(value, dict) and value.get("class_name") == "__keras_tensor__":
        yield path, value["config"]
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from tensor_inputs(v, (*path, k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from tensor_inputs(v, (*path, i))


def _keras_outputs(value):
    if isinstance(value, list) and len(value) == 3 and isinstance(value[0], str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _keras_outputs(item)
    else:
        raise ValueError("invalid Functional endpoint")


def keras_graph(model):
    import networkx as nx

    require(model["class_name"] == "Functional", "expected Keras 3 Functional JSON")
    config = model["config"]
    g = nx.MultiDiGraph(format="keras", name=config["name"], layers={})
    for layer in config["layers"]:
        name, op = layer["name"], layer["class_name"]
        require(name not in g.graph["layers"], f"duplicate layer {name}")
        g.graph["layers"][name] = layer["config"]
        calls = [{}] if op == "InputLayer" else layer["inbound_nodes"]
        for i, call in enumerate(calls):
            node = f"{name}@{i}"
            kwargs = {k: v for k, v in call.get("kwargs", {}).items()
                      if isinstance(v, (bool, str, float, int))}
            g.add_node(node, op=op, layer=name, call=i, kwargs=kwargs)
            for slot, tensor in tensor_inputs(call):
                source, visit, port = tensor["keras_history"]
                g.add_edge(f"{source}@{visit}", node, port=port, slot=list(slot),
                           shape=tensor.get("shape"), dtype=tensor.get("dtype"))
    for key in ("input_layers", "output_layers"):
        g.graph[key] = [[f"{name}@{i}", port]
                        for name, i, port in _keras_outputs(config[key])]
        if any(node not in g for node, _ in g.graph[key]):
            raise ValueError(f"missing {key} endpoint")
    return g


def _tensor_metadata(info):
    if not info.type.HasField("tensor_type"):
        return {}
    tensor = info.type.tensor_type
    shape = None
    if tensor.HasField("shape"):
        shape = [d.dim_value if d.HasField("dim_value") else d.dim_param or None
                 for d in tensor.shape.dim]
    return {"shape": shape, "dtype": tensor.elem_type}


def onnx_graph(model):
    import networkx as nx
    from onnx import AttributeProto, helper, shape_inference

    # Native inference fills value_info when definitions are available. Opaque
    # custom ops may leave ranks or dimensions unknown. Never substitute 1.
    graph = shape_inference.infer_shapes(model).graph
    metadata = {t.name: _tensor_metadata(t)
                for t in (*graph.input, *graph.value_info, *graph.output)}
    g = nx.MultiDiGraph(format="onnx", name=graph.name,
                        opsets={o.domain: o.version for o in model.opset_import})
    sources = {}
    if graph.sparse_initializer:
        raise ValueError("sparse initializers are unsupported")
    for tensor in (*graph.input, *graph.initializer):
        node = "value:" + tensor.name
        is_weight = hasattr(tensor, "dims")
        g.add_node(node, op="Initializer" if is_weight else "Input", tensor=tensor.name)
        if is_weight:
            metadata[tensor.name] = dict(shape=list(tensor.dims), dtype=tensor.data_type)
        g.nodes[node].update(metadata[tensor.name])
        sources[tensor.name] = node, 0
    for i, call in enumerate(graph.node):
        if any(a.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS) for a in call.attribute):
            raise ValueError("nested ONNX graphs require explicit control-flow lowering")
        node = f"op:{i}"
        attrs = {a.name: helper.get_attribute_value(a) for a in call.attribute
                 if a.type in (AttributeProto.INT, AttributeProto.FLOAT)}
        g.add_node(node, op=call.op_type, domain=call.domain, name=call.name, attrs=attrs)
        for slot, tensor in enumerate(call.input):
            if tensor:
                if tensor not in sources:
                    raise ValueError(f"missing producer for {tensor}")
                source, port = sources[tensor]
                g.add_edge(source, node, port=port, slot=slot, tensor=tensor,
                           **metadata.get(tensor, {}))
        for port, tensor in enumerate(call.output):
            if tensor:
                if tensor in sources:
                    raise ValueError(f"duplicate producer for {tensor}")
                sources[tensor] = node, port
    g.graph["outputs"] = {o.name: list(sources[o.name]) for o in graph.output}
    g.graph["output_metadata"] = {o.name: metadata[o.name] for o in graph.output}
    return g


def load_graph(path):
    import networkx as nx

    if path.suffix.lower() == ".onnx":
        import onnx
        g = onnx_graph(onnx.load(path, load_external_data=False))
    else:
        g = keras_graph(json.loads(path.read_text()))
    require(all("op" in data for _, data in g.nodes(data=True)), "missing producer in graph")
    require(nx.is_directed_acyclic_graph(g), "cyclic graph, expected explicit unrolled calls")
    return g


def topology(path):
    import networkx as nx

    g = load_graph(path)
    g.graph["scope"] = "topology only"
    return nx.node_link_data(g, edges="edges")


def main(argv=None, *, default_policy="topology"):
    import argparse
    import os
    from pathlib import Path
    from .n1_keras import (DEFAULT_STACK, DEFAULT_PLANNER, TICKS_PER_SECOND,
                           simulate_keras, write)
    from .resource_dag import chrome_trace

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("graph", type=Path, help="Keras Functional JSON or ONNX")
    cli.add_argument("--stack", type=Path, default=DEFAULT_STACK)
    cli.add_argument("--planner", type=Path, default=DEFAULT_PLANNER)
    cli.add_argument("--policy", choices=("cold", "m19", "structure", "dense-screen", "projection-tick", "topology"), default=default_policy)
    cli.add_argument("--w8-weight", action="append", default=[], help="projection-tick weight identity to price at W8")
    cli.add_argument("--context", type=int, help="dense-screen KV history length (default 128)")
    cli.add_argument("--lookahead", type=int, default=4, help="earliest PI prefetch, in operations")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--plan-out", type=Path)
    cli.add_argument("--trace", type=Path)
    args = cli.parse_args(argv)
    dest = [p.resolve() for p in (args.out, args.plan_out, args.trace) if p]
    if len(set(dest)) != len(dest) or args.graph.resolve() in dest:
        cli.error("choose separate paths for graph and outputs")
    if args.policy in ("structure", "dense-screen", "projection-tick", "topology") and (args.plan_out or args.trace):
        cli.error(f"{args.policy} does not export a trace or plan")
    if args.context is not None and args.policy != "dense-screen":
        cli.error("--context applies only to dense-screen")
    if args.w8_weight and args.policy != "projection-tick":
        cli.error("--w8-weight applies only to projection-tick")
    protected = (args.stack.resolve(), args.planner.resolve())
    for path in dest:
        if path.exists() or path.is_symlink() or not path.parent.is_dir() or not os.access(path.parent, os.W_OK | os.X_OK) or any(path.is_relative_to(root) for root in protected):
            cli.error("outputs must be new files in existing directories outside stack and planner")
    if args.policy == "topology":
        evidence = topology(args.graph)
    elif args.policy == "dense-screen":
        from .dense_keras import screen
        evidence = screen(args.graph, 128 if args.context is None else args.context)
    elif args.policy == "projection-tick":
        from .projection_tick import evaluate
        evidence = evaluate(load_graph(args.graph), w8_weights=args.w8_weight)
    else:
        evidence, plan, schedule = simulate_keras(args.graph, planner=args.planner,
                                                stack=args.stack, lookahead=args.lookahead, policy=args.policy)
    if args.plan_out:
        write(args.plan_out, plan)
    if args.trace:
        write(args.trace, chrome_trace(schedule, TICKS_PER_SECOND, title="N1 Keras Tick"))
    if args.out:
        write(args.out, evidence)
    print(json.dumps(evidence, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
