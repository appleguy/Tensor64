"""Lower the H1/K1 trainer shapes at 07e7958ee to cached decode budgets."""
from math import prod

from .model_graph import onnx_graph
from .projection_tick import PI_MB_S, evaluate

TRAINER_REVISION = "07e7958ee"
FLA_SOURCE = "44464f64e8f4d3d1da22ba6364915254331f3cf8"
DOMAIN = "t64.h1k1"
WIDTH, HEADS, KV_HEADS, HEAD_DIM, FFN, VOCAB = 512, 8, 4, 64, 1152, 2048
LEXICAL_ROWS, LEXICAL_WIDTH, BANKS = 458752, 32, 8
VISITS = {
    "H1": tuple((i, "GQA" if i % 4 == 3 else "GDN2") for i in range(12)),
    "K1": tuple((i, "GQA") for i in (0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 5)),
}


def graph(architecture, context):
    """Build a weight-free topology. State tensors are logical inputs and outputs."""
    from onnx import TensorProto as T, helper as h

    if not 1 <= context <= 512:
        raise ValueError("context must be within the trainer's 512-token window")
    visits = VISITS[architecture]
    inputs = [h.make_tensor_value_info("token", T.INT64, [1]),
              h.make_tensor_value_info("doc_and_previous_ids", T.INT64, [1, 5])]
    doc = "doc_and_previous_ids"
    outputs, values, weights, nodes = [], [], {}, []

    def weight(name, *shape):
        if name not in weights:
            weights[name] = T(name=name, dims=shape, data_type=T.FLOAT)
        return name

    def op(kind, name, size, *sources, domain=DOMAIN):
        values.append(h.make_tensor_value_info(name, T.FLOAT, [1, size]))
        nodes.append(h.make_node(kind, sources, [name], name=name, domain=domain))
        return name

    def state(name, shape):
        prior, present = name + ".prior", name + ".present"
        inputs.append(h.make_tensor_value_info(prior, T.FLOAT, shape))
        outputs.append(h.make_tensor_value_info(present, T.FLOAT, shape))
        return prior, present

    def project(name, source, columns, rows, asset):
        kernel = weight(asset, rows, columns)
        values.append(h.make_tensor_value_info(name, T.FLOAT, [1, rows]))
        nodes.append(h.make_node("Gemm", [source, kernel], [name], name=name, transB=1))
        return name

    table = weight("vocab", VOCAB, WIDTH)
    embedded = op("Gather", "embedding", WIDTH, table, "token", domain="")
    features = BANKS * LEXICAL_WIDTH
    rows = op("HashedLexicalRows", "lexical.raw", features, "token", doc,
              weight("lexical.rows", LEXICAL_ROWS, LEXICAL_WIDTH))
    prior, present = state("lexical.ring", [3, features])
    lexical = op("CausalLexicalFilter", "lexical.filtered", features, rows, prior, doc,
                 weight("lexical.filter", 4, features))
    nodes.append(h.make_node("LexicalAppend", [prior, rows, doc], [present], domain=DOMAIN))
    key = project("lexical.key", lexical, features, WIDTH, "lexical.key.weight")
    val = project("lexical.value", lexical, features, WIDTH, "lexical.value.weight")
    hidden = op("LexicalGatedResidual", "lexical.residual", WIDTH, embedded, key, val)

    for visit, (block, mixer) in enumerate(visits):
        name, asset = f"visit{visit:02}", f"block{block:02}"
        if architecture == "K1" and visit in (1, 5, 9):
            pass_id = visit // 4
            base = hidden
            hidden = op("Add", f"pass{pass_id}.start", WIDTH, base,
                        weight(f"pass{pass_id}.embedding", WIDTH), domain="")
        z = op("RMSNorm", name + ".norm1", WIDTH, hidden, weight(name + ".gain1", WIDTH))
        q = project(name + ".q", z, WIDTH, WIDTH, asset + ".q")
        kv_width = WIDTH if mixer == "GDN2" else KV_HEADS * HEAD_DIM
        k = project(name + ".k", z, WIDTH, kv_width, asset + ".k")
        v = project(name + ".v", z, WIDTH, kv_width, asset + ".v")
        if mixer == "GDN2":
            conv = []
            for kind, source in (("q", q), ("k", k), ("v", v)):
                prefix = f"{name}.{kind}_conv"
                prior, present = state(prefix, [3, WIDTH])
                conv.append(op("ShortCausalConvSiLU", prefix, WIDTH, source, prior, doc,
                               weight(f"{asset}.{kind}_conv", WIDTH, 4)))
                nodes.append(h.make_node("ShortConvAppend", [prior, source, doc], [present], domain=DOMAIN))
            f = project(name + ".f0", z, WIDTH, HEAD_DIM, asset + ".f0")
            f = project(name + ".f1", f, HEAD_DIM, WIDTH, asset + ".f1")
            b = project(name + ".b", z, WIDTH, WIDTH, asset + ".b")
            w = project(name + ".w", z, WIDTH, WIDTH, asset + ".w")
            prior, present = state(name + ".matrix", [HEADS, HEAD_DIM, HEAD_DIM])
            mixed = name + ".recurrence"
            values.append(h.make_tensor_value_info(mixed, T.FLOAT, [1, WIDTH]))
            nodes.append(h.make_node(
                "GDN2RecurrentStep", [*conv, f, b, w, prior, doc, weight(asset + ".A_log", HEADS),
                                      weight(asset + ".dt_bias", WIDTH)],
                [mixed, present], name=mixed, domain=DOMAIN))
            g = project(name + ".g0", z, WIDTH, HEAD_DIM, asset + ".g0")
            g = project(name + ".g1", g, HEAD_DIM, WIDTH, asset + ".g1")
            mixed = op("GatedOutputRMSNorm", name + ".out_norm", WIDTH, mixed, g,
                       weight(asset + ".g1.bias", WIDTH), weight(asset + ".out_gain", HEAD_DIM))
        else:
            q = op("QKNormRoPE", name + ".rot_q", WIDTH, q, doc, weight(asset + ".q_gain", HEAD_DIM))
            k = op("QKNormRoPE", name + ".rot_k", kv_width, k, doc, weight(asset + ".k_gain", HEAD_DIM))
            prior, present = state(name + ".kv", [2, KV_HEADS, context, HEAD_DIM])
            nodes.append(h.make_node("KVAppend", [prior, k, v, doc], [present], domain=DOMAIN))
            attention = op("GroupedCausalAttention", name + ".attn", WIDTH, q, present, doc)
            mixed = op("HeadGate", name + ".gated", WIDTH, attention, z,
                       weight(asset + ".head_gate", HEADS, WIDTH), weight(asset + ".head_bias", HEADS))
        read = project(name + ".o", mixed, WIDTH, WIDTH, asset + ".o")
        residual = op("Add", name + ".attn_add", WIDTH, hidden, read, domain="")
        z = op("RMSNorm", name + ".norm2", WIDTH, residual, weight(name + ".gain2", WIDTH))
        gate = project(name + ".gate", z, WIDTH, FFN, asset + ".gate")
        up = project(name + ".up", z, WIDTH, FFN, asset + ".up")
        ff = op("SwiGLU", name + ".product", FFN, gate, up)
        ff = project(name + ".down", ff, FFN, WIDTH, asset + ".down")
        hidden = op("Add", name + ".ffn_add", WIDTH, residual, ff, domain="")
        if architecture == "K1" and visit in (4, 8, 12):
            hidden = op("PassResidualGate", f"pass{pass_id}.end", WIDTH, base, hidden,
                        weight(f"pass{pass_id}.gate", WIDTH))
    tail = op("RMSNorm", "final_norm", WIDTH, hidden, weight("final_gain", WIDTH))
    logits = project("logits", tail, WIDTH, VOCAB, table)
    outputs.append(h.make_tensor_value_info(logits, T.FLOAT, [1, VOCAB]))
    descriptor = h.make_graph(nodes, architecture.lower() + "_cached_decode", inputs, outputs,
                              initializer=weights.values(), value_info=values)
    return onnx_graph(h.make_model(descriptor, opset_imports=[h.make_opsetid("", 21), h.make_opsetid(DOMAIN, 1)]))


def budget(architecture, context):
    g = graph(architecture, context)
    result = evaluate(g, w8_weights=["vocab"])
    visits = VISITS[architecture]
    attention = sum(mixer == "GQA" for _, mixer in visits)
    delta = len(visits) - attention
    # Footprints price packed target state. ONNX shapes express logical floats.
    kv = attention * context * 2 * KV_HEADS * (HEAD_DIM + 2)
    matrix_entries = delta * HEADS * HEAD_DIM * HEAD_DIM
    matrix_bytes = matrix_entries * 4
    conv_entries = delta * 3 * 3 * WIDTH  # Q/K/V and three prior positions each.
    lexical_ring = 3 * BANKS * LEXICAL_WIDTH * 2
    mib = 1 << 20
    small_resident = 0
    for node, data in g.nodes(data=True):
        if (data["op"] == "Initializer" and data["tensor"] != "lexical.rows"
                and not any(g.nodes[user]["op"] == "Gemm" for user in g.successors(node))):
            small_resident += 4 * prod(data["shape"])
    other = (2 * mib + (300 + 256 + 128) * 1024 + small_resident + VOCAB * 4
             + 2 * HEADS * context * 4 + context * 128 + 64)
    weight_bytes = result["unique_projection_bytes"]
    lexical_table = LEXICAL_ROWS * (LEXICAL_WIDTH + 2)
    lexical_token = BANKS * (LEXICAL_WIDTH + 2)
    embedding_token = 8 * WIDTH + 8  # One packed W8 group including qtable fields.
    macs = attention * context * WIDTH
    per_attention_us = context * WIDTH * (1 / 14.804 + 1 / 18.102)
    attention_ms = attention * per_attention_us / 1000
    attention_schedule = evaluate(g, w8_weights=["vocab"], operator_prices={
        DOMAIN + ":GroupedCausalAttention": ("rsp", per_attention_us),
    })
    service_ms = result["resource_service_ms"]
    pi_with_rows_ms = service_ms["pi"] + (embedding_token + lexical_token) / PI_MB_S / 1000
    resource_floor = max(pi_with_rows_ms, service_ms["rsp"] + attention_ms)
    screen = attention_schedule["projection_schedule_ms"]
    return {
        "trainer_revision": TRAINER_REVISION, "fla_source_revision": FLA_SOURCE if delta else None,
        "architecture": architecture, "context": context,
        "visits": [{"visit": i, "weight_block": block, "mixer": mixer}
                   for i, (block, mixer) in enumerate(visits)],
        "state_owners": sorted(name for name in g.graph["outputs"] if name.endswith(".present")),
        "projection": result,
        "kv_int8_fp16_scales_bytes": kv,
        "kv_bf16_bytes": attention * context * 2 * KV_HEADS * HEAD_DIM * 2,
        "gdn_fp32_matrix_bytes": matrix_bytes, "gdn_fp16_short_conv_bytes": conv_entries * 2,
        "gdn_fp32_short_conv_bytes": conv_entries * 4,
        "gdn_matrix_pass_min_rdram_bytes_per_token": 2 * matrix_bytes,
        "gdn_matrix_decay_multiplies_per_token": matrix_entries,
        "gdn_matrix_macs_per_token": 3 * matrix_entries,
        "lexical_fp16_ring_bytes": lexical_ring, "small_resident_parameters_fp32_bytes": small_resident,
        "other_rdram_budget_bytes": other,
        "rdram_total_bytes": other + lexical_ring + kv + matrix_bytes + conv_entries * 2,
        "lexical_w8_fp16_scale_table_bytes": lexical_table,
        "lexical_selected_payload_max_bytes_per_token": lexical_token,
        "embedding_w8_group_bytes_per_token": embedding_token,
        "cart_image_budget_bytes": weight_bytes + small_resident + lexical_table + mib,
        "pi_service_with_row_payload_ms": pi_with_rows_ms,
        "attention_qk_and_av_macs_per_token": 2 * macs, "attention_rsp_proxy_ms": attention_ms,
        "modeled_resource_floor_ms": resource_floor,
        "projection_and_attention_screen_ms": screen,
        "unpriced_budget_to_1200_ms": 1200 - screen,
    }


if __name__ == "__main__":
    import argparse
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--architecture", choices=VISITS, nargs="+", default=list(VISITS))
    cli.add_argument("--context", type=int, nargs="+", default=[128, 384])
    args = cli.parse_args()
    print(json.dumps([budget(arch, ctx) for arch in args.architecture for ctx in args.context], indent=2))
