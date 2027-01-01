"""Config of a hybrid Gated DeltaNet-2 / gated grouped-attention decoder (model_type "gptx3") -> ONNX graph, one position.

Layer order, matrix shapes and ties follow the published modeling file; operators are the shared ones of operators.py.
"""
import json
from pathlib import Path


def graph(config):
    from onnx import TensorProto as T, helper as h
    from codesign.event_sim.model_graph import onnx_graph
    c = config if isinstance(config, dict) else json.loads(Path(config).read_text())
    width, ffn, words, size = c["hidden_size"], c["intermediate_size"], c["vocab_size"], c["head_dim"]
    heads, pairs, rotary = c["num_attention_heads"], c["num_key_value_heads"], c["rotary_dim"]
    delta_size, taps, every = c["gdn_head_dim"], c["conv_size"], c["gdn_layers_per_gqa"] + 1
    span, domain = c["max_position_embeddings"], "tensor64"
    nodes, values, weights = [], [], {}
    inputs, outputs = [h.make_tensor_value_info("token", T.INT64, [1])], []

    def weight(name, *shape):
        weights.setdefault(name, T(name=name, dims=shape, data_type=T.FLOAT))
        return name

    def op(kind, name, n, *sources, domain=domain, **attrs):
        nodes.append(h.make_node(kind, sources, [name], name=name, domain=domain, **attrs))
        values.append(h.make_tensor_value_info(name, T.FLOAT, [1, n]))
        return name

    def project(name, x, columns, rows, asset=None, bias=False):
        extra = [weight(name + ".bias", rows)] if bias else []
        return op("Gemm", name, rows, x, weight(asset or name + ".weight", rows, columns), *extra, domain="", transB=1)

    def state(name, *shape):
        inputs.append(h.make_tensor_value_info(name + ".prior", T.FLOAT, shape))
        return name + ".prior"

    def norm(name, x, n=width):
        return op("RMSNorm", name, n, x, weight(name + ".weight", n))

    def delta(name, z):
        rows = []
        for channel in "qkv":
            x = project(f"{name}.{channel}_proj", z, width, width)
            conv = f"{name}.{channel}_conv1d"
            rows.append(op("ShortCausalConvSiLU", conv, width, x, state(conv, taps - 1, width), weight(conv + ".weight", width, taps), taps=taps))
        low = lambda part, bias=False: project(f"{name}.{part}.1", project(f"{name}.{part}.0", z, width, delta_size), delta_size, width, bias=bias)
        decay, erase, write = low("f_proj"), project(f"{name}.b_proj", z, width, width), project(f"{name}.w_proj", z, width, width)
        step = op("GDN2RecurrentStep", name + ".step", width, *rows, decay, erase, write,
                  state(name + ".step", width // delta_size, delta_size, delta_size), weight(name + ".A_log", width // delta_size),
                  weight(name + ".dt_bias", width), heads=width // delta_size, head_dim=delta_size)
        return op("GatedOutputRMSNorm", name + ".o_norm", width, step, low("g_proj", True), weight(name + ".o_norm.weight", delta_size)), width

    def attention(name, z):
        wide = heads * size
        both = project(name + ".q_gate_proj", z, width, 2 * wide)
        q = op("Slice", name + ".q", wide, both, domain="")
        gate = op("Slice", name + ".gate", wide, both, domain="")
        k, v = (project(f"{name}.{x}_proj", z, width, pairs * size) for x in "kv")
        q = op("QKNormRoPE", name + ".q_norm", wide, q, weight(name + ".q_norm.weight", size), rotary=rotary)
        k = op("QKNormRoPE", name + ".k_norm", pairs * size, k, weight(name + ".k_norm.weight", size), rotary=rotary)
        y = op("GroupedCausalAttention", name + ".attention", wide, q, k, v, state(name + ".history", 2, pairs, span, size),
               span=span, heads=heads, kv_heads=pairs, head_dim=size)
        return op("SigmoidGate", name + ".gated", wide, y, gate), wide

    table = weight("wte.weight", words, width)
    x = op("Gather", "wte", width, table, "token", domain="")
    for i in range(c["num_hidden_layers"]):
        name = f"h.{i}"
        mixed, wide = (attention if (i + 1) % every == 0 else delta)(name + ".attn", norm(name + ".ln_1", x))
        x = op("Add", name + ".add_1", width, x, project(name + ".attn.o_proj", mixed, wide, width), domain="")
        z = norm(name + ".ln_2", x)
        up = op("SwiGLU", name + ".mlp.product", ffn, project(name + ".mlp.w_gate", z, width, ffn), project(name + ".mlp.w_up", z, width, ffn))
        x = op("Add", name + ".add_2", width, x, project(name + ".mlp.w_down", up, ffn, width), domain="")
    project("lm_head", norm("ln_f", x), width, words, table if c["tie_word_embeddings"] else None)
    outputs.append(h.make_tensor_value_info("lm_head", T.FLOAT, [1, words]))
    return onnx_graph(h.make_model(h.make_graph(nodes, c["model_type"], inputs, outputs, initializer=weights.values(), value_info=values),
                                   opset_imports=[h.make_opsetid("", 21), h.make_opsetid(domain, 1)]))
