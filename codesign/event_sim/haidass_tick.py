"""Weight-free cached graph for Haidass-2.0-146M-Instruct (860af548)."""
from math import ceil

from .model_graph import onnx_graph
from .projection_tick import PI_MB_S, evaluate

REVISION = "860af548450cdbc4d5d7f90325a86b1dad95f53b"
WIDTH, HEADS, HEAD_DIM, LAYERS, FFN, VOCAB = 512, 8, 64, 31, 1664, 36864
NGRAM_ROWS, NGRAM_RANK = 234376, 64


def graph(context, *, boris=False):
    """Make an ONNX topology descriptor, with explicit custom stateful cuts.

    Initializers carry shape/type only. This descriptor is not an executable model.
    """
    from onnx import TensorProto as T, helper as h

    inputs = [h.make_tensor_value_info("token", T.INT64, [1])]
    outputs, values, weights, nodes = [], [], {}, []

    def value(name, size):
        values.append(h.make_tensor_value_info(name, T.FLOAT, [1, size]))
        return name

    def weight(name, *shape):
        if name not in weights:
            weights[name] = T(name=name, dims=shape, data_type=T.FLOAT)
        return name

    def op(kind, name, size, *sources, domain="t64.haidass"):
        out = value(name, size)
        nodes.append(h.make_node(kind, sources, [out], name=name, domain=domain))
        return out

    def project(name, source, source_size, size, table=None):
        kernel = weight(name + ".weight", size, source_size) if table is None else table
        out = value(name, size)
        nodes.append(h.make_node("Gemm", [source, kernel], [out], name=name, transB=1))
        return out

    vocab = 32768 if boris else VOCAB
    table = weight("vocab", vocab, WIDTH)
    inputs.append(h.make_tensor_value_info("document_position_and_token_history", T.INT64, [1, 4]))
    doc = "document_position_and_token_history"
    state = op("Gather", "embed", WIDTH, table, "token", domain="")
    first = None
    for i in range(LAYERS):
        name = f"l{i:02}"
        if i == 2:
            gram = op("DocumentNgram", "ngram.row", NGRAM_RANK, "token", doc,
                      weight("ngram.rows", NGRAM_ROWS, NGRAM_RANK))
            delta = project("ngram.project", gram, NGRAM_RANK, WIDTH)
            state = op("Add", "ngram.residual", WIDTH, state, delta, domain="")
        normalized = op("RMSNorm", name + ".attn_in", WIDTH, state, weight(name + ".norm1", WIDTH))
        qkv = project(name + ".qkv", normalized, WIDTH, 3 * WIDTH)
        canon_in = name + ".canon_in"
        inputs.append(h.make_tensor_value_info(canon_in, T.FLOAT, [2, 3 * WIDTH]))
        canon = op("CanonQKV", name + ".canon", 3 * WIDTH, qkv, canon_in, doc,
                   weight(name + ".canon.weight", 3 * WIDTH, 3))
        canon_next = h.make_tensor_value_info(name + ".canon_next", T.FLOAT, [2, 3 * WIDTH])
        nodes.append(h.make_node("CanonAppend", [canon_in, qkv, doc], [canon_next.name],
                                 domain="t64.haidass"))
        outputs.append(canon_next)
        if boris:
            query = op("FullRoPE", name + ".q", WIDTH, canon, doc)
            key = op("FullRoPE", name + ".k", WIDTH, canon, doc)
        else:
            query = op("QKNormPartialRoPE", name + ".q", WIDTH, canon, doc,
                       weight(name + ".qnorm", HEAD_DIM))
            key = op("QKNormPartialRoPE", name + ".k", WIDTH, canon, doc,
                     weight(name + ".knorm", HEAD_DIM))
        val = op("SplitV", name + ".v", WIDTH, canon)
        if first is None:
            first = val
        elif not boris:
            val = op("ValueMix", name + ".v_mixed", WIDTH, val, first,
                     weight(name + ".mix", 2))
        prior = name + ".kv_in"
        shape = [2, HEADS, context, HEAD_DIM]
        inputs.append(h.make_tensor_value_info(prior, T.FLOAT, shape))
        present = h.make_tensor_value_info(name + ".kv_next", T.FLOAT, shape)
        nodes.append(h.make_node("KVAppend", [prior, key, val, doc], [present.name], domain="t64.haidass"))
        outputs.append(present)
        attention = op("CausalAttention", name + ".attn", WIDTH, query, present.name, doc)
        gate = attention if boris else op("HeadGate", name + ".gated", WIDTH, attention, normalized,
                                          weight(name + ".gate.weight", HEADS, WIDTH))
        projected = project(name + ".o", gate, WIDTH, WIDTH)
        residual = op("Add", name + ".attn_residual", WIDTH, state, projected, domain="")
        mlp_in = op("RMSNorm", name + ".mlp_in", WIDTH, residual, weight(name + ".norm2", WIDTH))
        both = project(name + ".gate_up", mlp_in, WIDTH, 2 * FFN)
        product = op("SwiGLU", name + ".product", FFN, both)
        delta = project(name + ".down", product, FFN, WIDTH)
        state = op("Add", name + ".mlp_residual", WIDTH, residual, delta, domain="")
    tail = op("RMSNorm", "final_norm", WIDTH, state, weight("final_norm.weight", WIDTH))
    logits = project("logits", tail, WIDTH, vocab, table=table)
    outputs.append(h.make_tensor_value_info(logits, T.FLOAT, [1, vocab]))
    descriptor = h.make_graph(nodes, "boris_cached_decode" if boris else "haidass_cached_decode", inputs, outputs,
                              initializer=weights.values(), value_info=values)
    return onnx_graph(h.make_model(descriptor, opset_imports=[
        h.make_opsetid("", 21), h.make_opsetid("t64.haidass", 1)]))


def budget(context):
    if not 1 <= context <= 2048:
        raise ValueError("context must fit the model's trained positions")
    g = graph(context)
    w4 = evaluate(g)
    w8_head = evaluate(g, w8_weights=["vocab"])
    w8_all_bytes = w8_head["traffic"]["w8_bytes"] + LAYERS * sum(
        rows * (columns + 4) for rows, columns in
        [(3 * WIDTH, WIDTH), (WIDTH, WIDTH), (2 * FFN, WIDTH), (WIDTH, FFN)]
    ) + WIDTH * (NGRAM_RANK + 4)
    mib = 1 << 20
    kv = LAYERS * context * 2 * HEADS * (HEAD_DIM + 2)
    canon = LAYERS * 2 * 3 * WIDTH * 2
    local = (2 * mib + (300 + 256 + 128) * 1024 + VOCAB * 4 + canon
             + 2 * HEADS * context * 4 + context * 128 + 4 * WIDTH
             + 4 * (LAYERS * (3 * WIDTH * 3 + 2 * WIDTH + 2 * HEAD_DIM + HEADS * WIDTH + 2)))
    macs = LAYERS * HEADS * HEAD_DIM * context
    attn_rsp_ms = macs * (1 / 14.804 + 1 / 18.102) / 1000
    for result in (w4, w8_head):
        # Different resources may overlap. The largest isolated resource load
        # is a stronger necessary condition than adding two makespans.
        result["with_attention_resource_floor_ms"] = max(
            result["resource_service_ms"]["pi"], result["resource_service_ms"]["rsp"] + attn_rsp_ms
        )
        active = result["unique_projection_bytes"]
        indexes = 210938 * 8 + 23437 * 12  # Exact keys (32/64) plus uint32 row indices.
        result["dense_sd_min_bytes_with_cart_gram_index"] = max(0, active + indexes + mib - 64 * mib)
        result["image_bytes_with_w8_gram_rows"] = active + indexes + mib + NGRAM_ROWS * (NGRAM_RANK + 4)
    return {
        "revision": REVISION, "context": context,
        "w4_body_w4_head": w4, "w4_body_w8_head": w8_head, "all_w8_shape_bytes": w8_all_bytes,
        "all_w8_pi_service_floor_ms": w8_all_bytes / PI_MB_S / 1000,
        "int8_kv_plus_fp16_scales_bytes": kv, "fp16_canon_bytes": canon,
        "other_rdram_budget_bytes": local, "rdram_total_bytes": local + kv,
        "kv_fp16_bytes": LAYERS * context * 2 * HEADS * HEAD_DIM * 2,
        "attention_qk_and_av_macs": 2 * macs, "attention_rsp_proxy_ms": attn_rsp_ms,
    }


if __name__ == "__main__":
    import argparse
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--context", type=int, nargs="+", default=[128, 384])
    args = cli.parse_args()
    print(json.dumps([budget(context) for context in args.context], indent=2))
