"""One-position dense decoders from the public English comparison.

These are shape-only ONNX descriptors. The KV transformation for Boris is
a proposed cached equivalent of its document-masked, full-sequence forward.
"""
from math import prod

from . import haidass_tick
from .model_graph import onnx_graph
from .projection_tick import PI_MB_S, PI_SETUP_US, Stage

REVISIONS = {"boris": "4342d623", "haidass": haidass_tick.REVISION, "smol": "12fd25f7"}
MIB = 1 << 20


def llama_graph(context, *, width, layers, heads, kv_heads, inner, vocab):
    """Bias-free tied Llama, RoPE at head dimension 64, separate Q/K/V calls."""
    from onnx import TensorProto as T, helper as h

    if min(context, layers, kv_heads, inner, vocab) < 1 or width != heads * 64 or heads % kv_heads:
        raise ValueError("unsupported Llama geometry")
    domain = "t64.llama"
    nodes, metadata, weights, outputs = [], [], [], []

    def tensor(name, *shape):
        return h.make_tensor_value_info(name, T.FLOAT, shape)

    def weight(name, *shape):
        weights.append(T(name=name, dims=shape, data_type=T.FLOAT))
        return name

    def op(kind, name, size, *sources, ns=domain, **attrs):
        nodes.append(h.make_node(kind, sources, [name], name=name, domain=ns, **attrs))
        metadata.append(tensor(name, 1, size))
        return name

    def project(name, x, rows, columns=width, asset=None):
        return op("Gemm", name, rows, x, asset or weight(name + ".weight", rows, columns),
                  ns="", transB=1)

    def norm(name, x):
        return op("RMSNorm", name, width, x, weight(name + ".gain", width))

    inputs = [h.make_tensor_value_info(k, T.INT64, [1]) for k in ("token", "position")]
    table = weight("vocab", vocab, width)
    x = op("Gather", "embedding", width, table, "token", ns="")
    for i in range(layers):
        prefix = f"l{i:02}."
        z = norm(prefix + "norm1", x)
        q = project(prefix + "q", z, width)
        k = project(prefix + "k", z, kv_heads * 64)
        v = project(prefix + "v", z, kv_heads * 64)
        q = op("FullRoPE", prefix + "rot_q", width, q, "position")
        k = op("FullRoPE", prefix + "rot_k", kv_heads * 64, k, "position")
        shape = (2, kv_heads, context, 64)
        prior, present = prefix + "prior", prefix + "present"
        inputs.append(tensor(prior, *shape))
        outputs.append(tensor(present, *shape))
        nodes.append(h.make_node("KVAppend", [prior, k, v, "position"], [present],
                                 domain=domain, name=present))
        read = op("CausalAttention", prefix + "attention", width, q, present, "position")
        x = op("Add", prefix + "residual1", width, x, project(prefix + "o", read, width), ns="")
        z = norm(prefix + "norm2", x)
        mid = op("SwiGLU", prefix + "product", inner, project(prefix + "gate", z, inner),
                 project(prefix + "up", z, inner))
        x = op("Add", prefix + "residual2", width, x, project(prefix + "down", mid, width, inner), ns="")
    project("logits", norm("norm", x), vocab, asset=table)
    outputs.append(tensor("logits", 1, vocab))
    graph = h.make_graph(nodes, "llama_decode", inputs, outputs, initializer=weights, value_info=metadata)
    return onnx_graph(h.make_model(graph, opset_imports=[h.make_opsetid("", 21), h.make_opsetid(domain, 1)]))


def describe(model, context, head_bits):
    """Price all dense calls except sampling. Leave PI staging and state placement to the scheduler."""
    if model not in REVISIONS or not 1 <= context <= 512 or head_bits not in (4, 8):
        raise ValueError("unsupported public decode")
    smol = model == "smol"
    if smol:
        g = llama_graph(context, width=576, layers=30, heads=9, kv_heads=3, inner=1536, vocab=49152)
    else:
        g = haidass_tick.graph(context, boris=model == "boris")
    g.graph.update(revision=REVISIONS[model], context=context, head_bits=head_bits)
    vocab, width = g.nodes["value:vocab"]["shape"]
    heads = width // 64
    small = canon = kv = layers = 0
    # W4 reads the whole 32-row tile band; W8 reads eight interleaved rows
    # and one scale word. Reads share the exact table with the logit scan.
    lookup = 8 * width + 8 if head_bits == 8 else width // 64 * 1032
    index = sd_rows = 0
    calls = {}
    for node, data in g.nodes(data=True):
        op = data["op"]
        if op == "Initializer":
            if data["tensor"] != "ngram.rows" and not any(g.nodes[n]["op"] == "Gemm" for n in g.successors(node)):
                small += 4 * prod(data["shape"])
            continue
        if op == "Input":
            if data["tensor"].endswith(".canon_in"):
                canon += prod(data["shape"]) * 2
            continue
        if op == "Gemm":
            continue
        if op == "Gather":
            stages = [Stage("read", "pi", (2 if head_bits == 8 else 1) * PI_SETUP_US + lookup / PI_MB_S),
                      Stage("decode", "cpu", 90 * width / 512)]
        elif op == "DocumentNgram":
            # Exact bigram keys fit uint32, trigram keys need uint64. Both
            # carry uint32 row IDs. Charge worst-case binary search lengths,
            # then one random sector (seven W8+FP16 rows packed per sector).
            index = 210938 * 8 + 23437 * 12
            sd_rows = ((234376 + 6) // 7) * 512
            lookup += 18 * 8 + 15 * 16 + 512
            stages = [Stage("keys", "cpu", 12)]
            for i in range(33):
                size = 8 if i < 18 else 16
                stages.extend([Stage(f"probe{i}", "pi", PI_SETUP_US + size / PI_MB_S),
                               Stage(f"compare{i}", "cpu", 1)])
            stages += [Stage("row_sd", "sd", 793), Stage("row_pi", "pi", PI_SETUP_US + 512 / PI_MB_S),
                       Stage("decode", "cpu", 18)]
        elif op == "CausalAttention":
            layers += 1
            stages = [Stage("qk", "rsp", width * context / 14.804),
                      Stage("softmax", "cpu", 24 + context * heads / 4),
                      Stage("av", "rsp", width * context / 18.102)]
        elif op == "KVAppend":
            shape = next(e["shape"] for _, _, e in g.in_edges(node, data=True) if e["slot"] == 0)
            kv += prod(shape[:-1]) * (shape[-1] + 2)
            stages = [Stage("append", "cpu", 60)]
        elif op == "SwiGLU":
            inner = next(iter(g.out_edges(node, data=True)))[2]["shape"][-1]
            stages = [Stage("activation", "cpu", 30 + inner / 8)]
        elif op == "SplitV":
            stages = []  # view into the fused Canon result
        else:
            us = {"ValueMix": 30, "QKNormPartialRoPE": 60, "FullRoPE": 60,
                  "HeadGate": 975, "RMSNorm": 125, "CanonQKV": 215, "CanonAppend": 60,
                  "Add": 80}[op]
            stages = [Stage(op, "cpu", us * width / 512)]
        calls[node] = stages
    # Seven-row sectors live on SD. The search index and one sector landing
    # slot live on cart. Small parameters are copied to RDRAM at load time.
    runtime = (2 * MIB + (300 + 128) * 1024 + vocab * 4 + 2 * heads * context * 4
               + context * 128 + (width * 4 if model == "haidass" else 0))
    return g, calls, dict(rdram_bytes=runtime + kv + canon + small, kv_bytes=kv,
                          kv_layers=layers, canon_bytes=canon, small_parameters_bytes=small,
                          runtime_workspace_bytes=runtime, index_bytes=index, sd_row_store_bytes=sd_rows,
                          lookup_pi_bytes=lookup, cart_fixed_bytes=MIB + small + index + (512 if index else 0))
