"""Keras 3 projection graph for uniform dense, tied GQA/SwiGLU decoders.

Like n1_keras, read Functional JSON as data. Only authoring needs Keras.
This is a shape model, omitting positional math and cache operations. It
cannot run a checkpoint or price a full token. See n1_keras.md.
"""
import json

from .model_graph import require, tensor_inputs


def projection_graph(config):
    """Author from a Llama config or a real-checkpoints-v2 candidate row."""
    import keras
    import torch

    c = config
    require(c.get("model_type", c.get("family")) == "llama" and
            c.get("tie_word_embeddings") is True and not c.get("moe") and
            not c.get("attention_bias") and not c.get("mlp_bias") and
            c.get("hidden_act", "silu") == "silu" and not c.get("sliding_window")
            and not c.get("layer_types"), "expected a tied dense Llama geometry")
    width, heads = c["hidden_size"], c["num_attention_heads"]
    depth = c.get("num_hidden_layers", c.get("layer_count"))
    vocab = c.get("vocab_size", c.get("vocabulary_size"))
    dim = c.get("head_dim") or width // heads
    require(heads * dim == width and depth > 0, "unsupported projection dimensions")
    L = keras.layers
    require(keras.backend.backend() == "torch", "set KERAS_BACKEND=torch for meta tensors")
    with torch.device("meta"):
        ids = keras.Input((None,), dtype="int32")
        table = L.ReversibleEmbedding(vocab, width, tie_weights=True)
        x = table(ids)
        for _ in range(depth):
            h = L.RMSNormalization()(x)
            attn = L.GroupQueryAttention(dim, heads, c["num_key_value_heads"], use_bias=False)
            x = L.Add()([x, attn(h, h, use_causal_mask=True)])
            h = L.RMSNormalization()(x)
            gate = L.Dense(c["intermediate_size"], activation="silu", use_bias=False)(h)
            up = L.Dense(c["intermediate_size"], use_bias=False)(h)
            x = L.Add()([x, L.Dense(width, use_bias=False)(L.Multiply()([gate, up]))])
        return keras.Model(ids, table(L.RMSNormalization()(x), reverse=True),
                           name="dense_projection_graph")


def read_spec(graph, context):
    """Follow call edges from logits to IDs. Layer names and JSON order are arbitrary."""
    from .arm_pricing_v1 import ArmSpec

    require(graph["class_name"] == "Functional", "expected Keras Functional JSON")
    c = graph["config"]
    layers = {row["name"]: row for row in c["layers"]}
    require(len(layers) == len(c["layers"]), "duplicate layer")
    output, visit, port = c["output_layers"]
    table = layers.pop(output)
    require((visit, port) == (1, 0) and table["class_name"] == "ReversibleEmbedding"
            and table["config"]["tie_weights"], "expected a tied output table")
    width = table["config"]["output_dim"]

    def edge(tensor):
        name, node, index = tensor["keras_history"]
        require((node, index) == (0, 0), "unexpected sharing or multi-output operation")
        return name

    def take(name, kind, **attrs):
        layer = layers.pop(name, None)
        require(layer and layer["class_name"] == kind, f"expected {kind} at {name}")
        cfg = layer["config"]
        require(all(cfg.get(k) == v for k, v in attrs.items()), f"unsupported {kind} settings")
        call, = layer["inbound_nodes"]
        inputs = list(tensor_inputs(call))
        require(all(slot[0] == "args" for slot, _ in inputs), "unexpected tensor keyword")
        if kind == "GroupedQueryAttention":
            require(call["kwargs"].get("use_causal_mask") is True, "expected causal attention")
        return cfg, [edge(t) for _, t in inputs]

    gather, project = table["inbound_nodes"]
    require(project["kwargs"].get("reverse") is True and not gather["kwargs"].get("reverse"),
            "wrong vocabulary direction")
    (_, ids), = tensor_inputs(gather)
    require([edge(ids), 0, 0] == c["input_layers"] and
            layers.pop(edge(ids))["class_name"] == "InputLayer", "expected token IDs")
    (_, tail), = tensor_inputs(project)
    _, (x,) = take(edge(tail), "RMSNormalization")
    shapes = []
    while x != output:
        _, (middle, down) = take(x, "Add")
        _, (product,) = take(down, "Dense", use_bias=False, activation="linear", units=width)
        _, (gate, up) = take(product, "Multiply")
        ff, (h,) = take(gate, "Dense", use_bias=False, activation="silu")
        _, (other,) = take(up, "Dense", use_bias=False, activation="linear", units=ff["units"])
        _, (source,) = take(h, "RMSNormalization")
        require(other == h and source == middle, "broken SwiGLU residual")
        _, (x, attn) = take(middle, "Add")
        a, (q, v) = take(attn, "GroupedQueryAttention", use_bias=False,
                         use_gate=False, sliding_window=None)
        _, (source,) = take(q, "RMSNormalization")
        require(source == x and q == v and a["num_key_value_heads"] > 0
                and a["head_dim"] * a["num_query_heads"] == width
                and a["num_query_heads"] % a["num_key_value_heads"] == 0,
                "broken attention residual or incompatible head dimensions")
        shapes.append((ff["units"], a["num_key_value_heads"], a["head_dim"]))
    require(not layers and len(set(shapes)) == 1, "expected only uniform dense blocks")
    ffn, kv, dim = shapes[0]
    return ArmSpec(name=c["name"], hidden=width, layers=len(shapes), ffn=ffn,
                   vocab=table["config"]["input_dim"], kv_heads=kv, kv_head_dim=dim,
                   context=context, pi="fast")


def screen(path, context):
    from .arm_pricing_v1 import price_arm

    result = price_arm(read_spec(json.loads(path.read_text()), context))
    result["scope"] = ("Projection screen only. Historical fast PI, resident tied head, "
                       "no position, attention, full memory placement or cyclic timing.")
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Print a shape-only Keras graph from a Llama config")
    parser.add_argument("config", type=Path, help="HF config.json or real-checkpoints-v2 results")
    parser.add_argument("--candidate", help="exact model_id in the candidate catalog")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.candidate:
        config, = [m for m in config["candidates"] if m["model_id"] == args.candidate]
    print(projection_graph(config).to_json())
