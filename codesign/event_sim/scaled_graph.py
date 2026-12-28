"""Cached one-token descriptors for scaled native decoders."""

from dataclasses import dataclass
from math import prod

from .gemv_layout import Matrix, TILE_BYTES
from .model_graph import onnx_graph
from .projection_tick import projection

DOMAIN = "t64.scaled"
TRAINER_REVISIONS = {
    "S1": "7afaa51e2076cd403153ae88803134a1bf7c4c30",
    "S2": "6412f56a888c9fc4c15f3ed131757b2968530b6b",
}
KLM_TRAINER = "4790148250e1e72e34e5cd5ff43d13eafef85871"
WIDTH, VOCAB, HEADS, KV_HEADS, HEAD_DIM = 512, 2048, 8, 2, 64
LOCAL_SPAN = 96
EXPERTS, TOP_K, EXPERT_WIDTH = 8, 2, 384
LEXICAL_ROWS, BANKS = 294_912, 8
KV_WIDTH = KV_HEADS * HEAD_DIM
VISITS = {
    "S1": ("attention",) * 24,
    "S2": ("attention", "attention", "delta", "routed", "routed") * 4,
}


@dataclass(frozen=True)
class DenseShape:
    """S1-family shape overrides for a projected layout, with physical head rows."""

    layers: int
    ffn: int
    lexical: int
    vocab_rows: int
    local_span: int = LOCAL_SPAN
    early_query_heads: int = HEADS
    early_ffn: int | None = None
    kv_heads: int = KV_HEADS
    element_gate: bool = False
    delta_sites: tuple[int, ...] = ()

    def __post_init__(self):
        if min(self.layers, self.ffn, self.lexical, self.vocab_rows, self.local_span) < 1:
            raise ValueError("positive dimensions required")
        if self.layers % 4 or self.vocab_rows % 128:
            raise ValueError("expected complete four-block groups and 128-row output bands")
        if self.early_query_heads not in (4, HEADS):
            raise ValueError("expected four or eight 64-wide queries for the two KV heads")
        if self.early_ffn is not None and self.early_ffn <= 0:
            raise ValueError("positive early FFN width required")
        if self.kv_heads not in (2, 4, 8) or self.early_query_heads % self.kv_heads:
            raise ValueError("each KV head needs an equal, nonempty query group")
        if len(set(self.delta_sites)) != len(self.delta_sites) or any(
                type(i) is not int or not 0 < i < self.layers for i in self.delta_sites):
            raise ValueError("unique delta sites after first-value producer required")


def graph(architecture, context, *, dense=None):
    """Lower live decode for one position. State tensors have logical shapes."""
    from onnx import TensorProto as T, helper as h

    if type(context) is not int or not 1 <= context <= 512:
        raise ValueError("context must be within the trainer's 512-token window")
    s1 = architecture == "S1"
    if dense is not None and not s1:
        raise ValueError("dense shape overrides require the S1 family")
    visits = VISITS[architecture] if dense is None else tuple(
        "delta" if i in dense.delta_sites else "attention" for i in range(dense.layers))
    lexical_width = dense.lexical if dense else (64 if s1 else 32)
    vocab_rows = dense.vocab_rows if dense else VOCAB
    ffn_width = dense.ffn if dense else (1664 if s1 else 1792)
    local_span = dense.local_span if dense else LOCAL_SPAN
    kv_heads = dense.kv_heads if dense else KV_HEADS
    kv_width = kv_heads * HEAD_DIM
    token, doc = "token", "doc_and_previous_ids"
    inputs = [h.make_tensor_value_info(token, T.INT64, [1]),
              h.make_tensor_value_info(doc, T.INT64, [1, 5])]
    outputs, values, weights, nodes = [], [], {}, []

    def tensor(name, size, dtype=T.FLOAT):
        values.append(h.make_tensor_value_info(name, dtype, [1, size]))
        return name

    def weight(name, *shape):
        weights.setdefault(name, T(name=name, dims=shape, data_type=T.FLOAT))
        return name

    def op(kind, name, size, *sources, domain=DOMAIN, **attrs):
        nodes.append(h.make_node(kind, sources, [name], name=name, domain=domain, **attrs))
        return tensor(name, size)

    def state(name, shape):
        prior, present = name + ".prior", name + ".present"
        inputs.append(h.make_tensor_value_info(prior, T.FLOAT, shape))
        outputs.append(h.make_tensor_value_info(present, T.FLOAT, shape))
        return prior, present

    def append(kind, present, *sources, **attrs):
        nodes.append(h.make_node(kind, sources, [present], name=present, domain=DOMAIN, **attrs))

    def project(name, source, columns, rows, asset=None):
        return op("Gemm", name, rows, source, weight(asset or name + ".weight", rows, columns),
                  domain="", transB=1)

    def swiglu(name, z, width):
        gate = project(name + ".gate", z, WIDTH, width)
        up = project(name + ".up", z, WIDTH, width)
        product = op("SwiGLU", name + ".product", width, gate, up)
        return project(name + ".down", product, width, WIDTH)

    def lexical(hidden):
        features = BANKS * lexical_width
        raw = op("HashedLexicalRows", "lexical.raw", features, token, doc,
                 weight("lexical.rows", LEXICAL_ROWS, lexical_width), banks=BANKS)
        prior, present = state("lexical.ring", [3, features])
        filtered = op("CausalLexicalFilter", "lexical.filtered", features, raw, prior, doc,
                      weight("lexical.filter", 4, features), taps=4)
        append("LexicalAppend", present, prior, raw, doc)
        key = project("lexical.key", filtered, features, WIDTH)
        value = project("lexical.value", filtered, features, WIDTH)
        return op("LexicalGatedResidual", "lexical.residual", WIDTH, hidden, key, value)

    def attention(name, z, first_value, span, heads):
        query_width = heads * HEAD_DIM
        widths = (query_width, kv_width, kv_width)
        projections = []
        for channel, width in zip(("q", "k", "v"), widths):
            p = name + "." + channel
            x = project(p, z, WIDTH, width)
            if s1:
                prior, present = state(p + "_canon", [2, width])
                filtered = op("CausalProjection", p + "_canon", width, x, prior, doc,
                              weight(p + "_taps", 3, width), taps=3)
                append("CanonAppend", present, prior, x, doc)
                x = filtered
            projections.append(x)
        q, k, v = projections
        q = op("QKNormRoPE", name + ".rot_q", query_width, q, doc, weight(name + ".q_gain", HEAD_DIM))
        k = op("QKNormRoPE", name + ".rot_k", kv_width, k, doc, weight(name + ".k_gain", HEAD_DIM))
        if s1 and first_value is not None:
            v = op("ReusedValue", name + ".reuse_v", kv_width, v, first_value,
                   weight(name + ".value_gain", kv_heads), kv_heads=kv_heads, head_dim=HEAD_DIM)
        prior, present = state(name + ".kv", [2, kv_heads, span, HEAD_DIM])
        geometry = dict(span=span, heads=heads, kv_heads=kv_heads, head_dim=HEAD_DIM)
        append("KVAppend", present, prior, k, v, doc, **geometry)
        read = op("GroupedCausalAttention", name + ".attn", query_width, q, present, doc, **geometry)
        if dense and dense.element_gate:
            gate = project(name + ".gate", z, WIDTH, query_width)
            gated = op("SigmoidGate", name + ".gated", query_width, read, gate,
                       weight(name + ".element_bias", query_width))
        else:
            gated = op("HeadGate", name + ".gated", query_width, read, z,
                       weight(name + ".head_gate", heads, WIDTH), weight(name + ".head_bias", heads),
                       heads=heads, head_dim=HEAD_DIM)
        return gated, v

    def delta(name, z):
        conv = []
        for channel in ("q", "k", "v"):
            p = name + "." + channel
            x = project(p, z, WIDTH, WIDTH)
            prior, present = state(p + "_conv", [3, WIDTH])
            conv.append(op("ShortCausalConvSiLU", p + "_conv", WIDTH, x, prior, doc,
                           weight(p + "_taps", WIDTH, 4), taps=4))
            append("ShortConvAppend", present, prior, x, doc)
        f0 = project(name + ".f0", z, WIDTH, HEAD_DIM)
        f = project(name + ".f1", f0, HEAD_DIM, WIDTH)
        b = project(name + ".b", z, WIDTH, WIDTH)
        w = project(name + ".w", z, WIDTH, WIDTH)
        prior, present = state(name + ".matrix", [HEADS, HEAD_DIM, HEAD_DIM])
        mixed = tensor(name + ".recurrence", WIDTH)
        nodes.append(h.make_node(
            "GDN2RecurrentStep", [*conv, f, b, w, prior, doc, weight(name + ".A_log", HEADS),
                                  weight(name + ".dt_bias", WIDTH)],
            [mixed, present], name=mixed, domain=DOMAIN, heads=HEADS, head_dim=HEAD_DIM))
        g0 = project(name + ".g0", z, WIDTH, HEAD_DIM)
        g = project(name + ".g1", g0, HEAD_DIM, WIDTH)
        return op("GatedOutputRMSNorm", name + ".out_norm", WIDTH, mixed, g,
                  weight(name + ".g1.bias", WIDTH), weight(name + ".out_gain", HEAD_DIM))

    def moe(name, z):
        # The live router ranks by sigmoid(score) + offset, normalizes the
        # selected unshifted scores, and binds weights by returned expert ID.
        ids = tensor(name + ".expert_ids", TOP_K, T.INT64)
        mix = tensor(name + ".mix", TOP_K)
        nodes.append(h.make_node(
            "MoERouter", [z, weight(name + ".router.weight", EXPERTS, WIDTH),
                          weight(name + ".router.offset", EXPERTS)],
            [ids, mix], name=name + ".router", domain=DOMAIN, experts=EXPERTS, top_k=TOP_K))
        shared = swiglu(name + ".shared", z, 1024)
        experts = []
        for rank in range(TOP_K):
            p = f"{name}.expert{rank:02}"
            routed = op("RoutedIdentity", p + ".input", WIDTH, z, ids, rank=rank)
            experts.append(swiglu(p, routed, EXPERT_WIDTH))
        return op("RoutedCombine", name + ".combine", WIDTH, mix, *experts, shared, top_k=TOP_K)

    table = weight("vocab", vocab_rows, WIDTH)
    hidden = op("Gather", "embedding", WIDTH, table, token, domain="")
    first_value = None
    for visit, kind in enumerate(visits):
        name = f"visit{visit:02}"
        heads = dense.early_query_heads if dense and visit < dense.layers // 2 else HEADS
        z = op("RMSNorm", name + ".norm1", WIDTH, hidden, weight(name + ".gain1", WIDTH))
        if kind == "delta":
            heads = HEADS  # DeltaDense always produces a full-width mixer output.
            mixed = delta(name, z)
        else:
            period = 4 if s1 else 5
            span = context if (visit + 1) % period == 0 else min(context, local_span)
            mixed, v = attention(name, z, first_value, span, heads)
            if s1 and visit == 0:
                first_value = v
        update = project(name + ".o", mixed, heads * HEAD_DIM, WIDTH)
        residual = op("Add", name + ".attn_add", WIDTH, hidden, update, domain="")
        z = op("RMSNorm", name + ".norm2", WIDTH, residual, weight(name + ".gain2", WIDTH))
        width = (dense.early_ffn if dense and dense.early_ffn and visit < dense.layers // 2
                 else ffn_width)
        change = moe(name, z) if kind == "routed" else swiglu(name + ".ffn", z, width)
        hidden = op("Add", name + ".ffn_add", WIDTH, residual, change, domain="")
        if visit == 1:
            hidden = lexical(hidden)

    tail = op("RMSNorm", "final_norm", WIDTH, hidden, weight("final_gain", WIDTH))
    logits = project("logits", tail, WIDTH, vocab_rows, table)
    outputs.append(h.make_tensor_value_info(logits, T.FLOAT, [1, vocab_rows]))
    descriptor = h.make_graph(nodes, architecture.lower() + "_cached_decode", inputs, outputs,
                              initializer=weights.values(), value_info=values)
    result = onnx_graph(h.make_model(
        descriptor, opset_imports=[h.make_opsetid("", 21), h.make_opsetid(DOMAIN, 1)]))
    result.graph.update(architecture=architecture, context=context,
                        trainer_revision=KLM_TRAINER if dense else TRAINER_REVISIONS[architecture])
    return result


def footprint(architecture, context, *, dense=None):
    """Budget packed cart assets and live RDRAM for one stream."""
    g = graph(architecture, context, dense=dense)
    lexical_width = g.nodes["value:lexical.rows"]["shape"][1]
    vocab_rows = g.nodes["value:vocab"]["shape"][0]
    mib = 1 << 20
    packed = {}
    small = 0
    kv_positions = 0
    first_width = 0
    for node, data in g.nodes(data=True):
        if data["op"] == "GroupedCausalAttention":
            kv_positions += data["attrs"]["span"] * data["attrs"]["kv_heads"]
            if not first_width:
                first_width = data["attrs"]["kv_heads"] * data["attrs"]["head_dim"]
        if data["op"] == "Initializer" and data["tensor"] != "lexical.rows":
            if not any(g.nodes[user]["op"] == "Gemm" for user in g.successors(node)):
                small += 4 * prod(data["shape"])
        if data["op"] == "Gemm":
            asset, matrix, _ = projection(g, node)
            packed[asset] = (vocab_rows * (WIDTH + 4) if asset == "vocab"
                             else prod(matrix.tiles) * TILE_BYTES)

    expert_bundle = TILE_BYTES * (2 * prod(Matrix("gate/up", EXPERT_WIDTH, WIDTH).tiles)
                                 + prod(Matrix("down", WIDTH, EXPERT_WIDTH).tiles))
    inactive = VISITS[architecture].count("routed") * (EXPERTS - TOP_K) * expert_bundle
    kv = kv_positions * 2 * (HEAD_DIM + 2)
    delta_visits = sum(d["op"] == "GDN2RecurrentStep" for _, d in g.nodes(data=True))
    matrix = delta_visits * HEADS * HEAD_DIM * HEAD_DIM * 4
    conv = delta_visits * 3 * 3 * WIDTH * 2
    canon = 2 * sum(prod(meta["shape"]) for name, meta in g.graph["output_metadata"].items()
                    if name.endswith("_canon.present"))
    first_value = first_width * 2 if canon else 0
    lexical_ring = 3 * BANKS * lexical_width * 2
    lexical_table = LEXICAL_ROWS * (lexical_width + 2)
    # Same runtime, 640-wide buffers, staging and working allowances as H1/K1.
    runtime = (2 * mib + (300 + 256 + 128) * 1024 + vocab_rows * 4
               + 2 * HEADS * context * 4 + context * 128 + 64)
    projected = sum(packed.values())
    return {
        "architecture": architecture, "context": context, "trainer_revision": g.graph["trainer_revision"],
        "projection_bytes": projected, "inactive_expert_bytes": inactive,
        "small_resident_parameters_fp32_bytes": small,
        "kv_int8_fp16_scales_bytes": kv, "kv_bf16_bytes": kv_positions * 2 * HEAD_DIM * 2,
        "gdn_fp32_matrix_bytes": matrix, "gdn_fp16_short_conv_bytes": conv,
        "canon_fp16_ring_bytes": canon, "first_value_fp16_live_bytes": first_value,
        "lexical_fp16_ring_bytes": lexical_ring, "lexical_w8_fp16_scale_table_bytes": lexical_table,
        "lexical_selected_payload_max_bytes_per_token": BANKS * (lexical_width + 2),
        "embedding_w8_group_bytes_per_token": 8 * WIDTH + 8,
        "other_rdram_budget_bytes": runtime + small,
        "rdram_total_bytes": runtime + small + kv + matrix + conv + canon + first_value + lexical_ring,
        "cart_image_budget_bytes": projected + inactive + small + lexical_table + mib,
    }
