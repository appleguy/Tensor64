"""One-position Tick descriptor for KLM-1.6-Chat at the pinned Hub revision."""

from math import ceil, prod

from .model_graph import onnx_graph
from .projection_tick import PI_MB_S, PI_SETUP_US, Stage

REVISION = "8fb7672abf4334913d92627c1bd2b568e0c7e5c1"
DOMAIN = "t64.klm"
WIDTH, VOCAB, FFN, LAYERS = 512, 4160, 1408, 24
HEADS, KV_HEADS, HEAD_DIM = 8, 4, 64
DELTA_HEADS, DELTA_DIM, TAPS = 4, 128, 4
ATTENTION = tuple(range(3, LAYERS, 4))
NGRAM_WIDTH, INDEX_LEVELS = 32, 8
NGRAMS = (("bigram", 125000, 4), ("trigram", 38000, 8))
CPU_MHZ, READ_MB_S, WRITE_MB_S = 93.75, 38.70, 22.04


def _graph(context):
    from onnx import TensorProto as T, helper as h

    inputs, outputs, values, nodes, weights = [], [], [], [], {}

    def state(name, shape, dtype=T.FLOAT):
        before, after = name + ".prior", name + ".present"
        inputs.append(h.make_tensor_value_info(before, dtype, shape))
        outputs.append(h.make_tensor_value_info(after, dtype, shape))
        return before, after

    def tensor(name, size, dtype=T.FLOAT):
        values.append(h.make_tensor_value_info(name, dtype, [1, size]))
        return name

    def weight(name, *shape, dtype=T.FLOAT):
        weights.setdefault(name, T(name=name, dims=shape, data_type=dtype))
        return name

    def call(kind, name, sources, result, domain=DOMAIN, **attrs):
        nodes.append(h.make_node(kind, sources, result, name=name, domain=domain, **attrs))

    def op(kind, name, width, *sources, domain=DOMAIN, **attrs):
        x = tensor(name, width)
        call(kind, name, sources, [x], domain=domain, **attrs)
        return x

    def gemm(name, x, columns, rows, asset=None):
        return op("Gemm", name, rows, x, weight(asset or name + ".weight", rows, columns),
                  transB=1, domain="")

    def norm(name, x):
        return op("RMSNorm", name, WIDTH, x, weight(name + ".gain", WIDTH), eps=1e-6)

    token = "token"
    inputs.append(h.make_tensor_value_info(token, T.INT64, [1]))
    history, history_after = state("history", [2], T.INT64)
    documents, documents_after = state("documents", [context], T.INT64)
    cursor, cursor_after = state("cursor", [3], T.INT64)
    # cursor carries length, document position and document ID. EOS resets the
    # next token's document; absolute YaRN position uses the overall length.
    position = tensor("positions", 2, T.INT64)
    reset = tensor("reset", 1, T.BOOL)
    call("SequenceStep", "sequence", [token, history, documents, cursor],
         [position, reset, history_after, documents_after, cursor_after], span=context, eos_id=2)

    sources, normalized = [], []

    def residual_source(name, x):
        sources.append(x)
        normalized.append(op("NormalizeResidualSource", name, WIDTH, x, eps=1e-6))

    def residual_mix(name, partial=None):
        # KLM uses a learned per-consumer query multiplied by its learned gain.
        query = weight(name + ".query", WIDTH)
        gain = weight(name + ".query_gain", WIDTH)
        extra = [] if partial is None else [partial]
        return op("AttentionResidualMix", name, WIDTH, query, gain, *sources, *normalized, *extra,
                  completed=len(sources), partial=len(extra))

    def attention(name, x, v_first):
        kv_width = KV_HEADS * HEAD_DIM
        q = gemm(name + ".q", x, WIDTH, WIDTH)
        k = gemm(name + ".k", x, WIDTH, kv_width)
        v = gemm(name + ".v", x, WIDTH, kv_width)
        if v_first is None:
            v_first = v
        v_mixed = op("ValueMix", name + ".v_mixed", kv_width, v, v_first,
                     weight(name + ".v_mix", 2))
        geometry = dict(span=context, heads=HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM)
        rope = dict(yarn_factor=16.0, rope_theta=10000.0, yarn_original_positions=2048)
        q = op("QKNormYaRN", name + ".rot_q", WIDTH, q, position, weight(name + ".q_gain", HEAD_DIM),
               **rope)
        k = op("QKNormYaRN", name + ".rot_k", kv_width, k, position,
               weight(name + ".k_gain", HEAD_DIM), **rope)
        prior, present = state(name + ".kv", [2, KV_HEADS, context, HEAD_DIM])
        call("KVAppend", present, [prior, k, v_mixed, position, reset], [present], **geometry)
        read = op("GroupedCausalAttention", name + ".attn", WIDTH, q, present, documents_after,
                  **geometry)
        gate = gemm(name + ".gate", x, WIDTH, WIDTH)
        gated = op("SigmoidGate", name + ".gated", WIDTH, read, gate)
        return gated, v_first

    def delta(name, x):
        conv = []
        for channel in ("q", "k", "v"):
            p = name + "." + channel
            z = gemm(p, x, WIDTH, WIDTH)
            prior, present = state(p + "_conv", [TAPS - 1, WIDTH])
            conv.append(op("ShortCausalConvSiLU", p + "_conv", WIDTH, z, prior, reset, position,
                           weight(p + "_taps", WIDTH, 1, TAPS), taps=TAPS))
            call("ShortConvAppend", present, [prior, z, reset, conv[-1]], [present])
        f0 = gemm(name + ".f0", x, WIDTH, DELTA_DIM)
        f = gemm(name + ".f1", f0, DELTA_DIM, WIDTH)
        b = gemm(name + ".b", x, WIDTH, WIDTH)
        w = gemm(name + ".w", x, WIDTH, WIDTH)
        prior, present = state(name + ".matrix", [DELTA_HEADS, DELTA_DIM, DELTA_DIM])
        mixed = tensor(name + ".recurrence", WIDTH)
        call("GDN2RecurrentStep", mixed, [*conv, f, b, w, prior, reset, weight(name + ".A_log", DELTA_HEADS),
                                        weight(name + ".dt_bias", WIDTH)], [mixed, present],
             heads=DELTA_HEADS, head_dim=DELTA_DIM, decay_floor=-20.0)
        g0 = gemm(name + ".g0", x, WIDTH, DELTA_DIM)
        g1 = gemm(name + ".g1", g0, DELTA_DIM, WIDTH)
        return op("GatedOutputRMSNorm", name + ".out_norm", WIDTH, mixed, g1,
                  weight(name + ".g1.bias", WIDTH), weight(name + ".out_gain", DELTA_DIM), eps=1e-5)

    embed = op("Gather", "embedding", WIDTH, weight("vocab", VOCAB, WIDTH), token, domain="")
    residual_source("embedding.source", embed)
    lexical = []
    for bank, count, key_bytes in NGRAMS:
        dtype = T.INT32 if key_bytes == 4 else T.INT64
        row = op("NgramLookup", bank + ".lookup", NGRAM_WIDTH, token, history, reset,
                 weight(bank + ".keys", count, dtype=dtype),
                 weight(bank + ".rows", count + 1, NGRAM_WIDTH), keys=count, key_bytes=key_bytes)
        lexical.append(gemm(bank + ".project", row, NGRAM_WIDTH, WIDTH))
    ngram = op("Add", "ngram.sum", WIDTH, *lexical, domain="")
    residual_source("ngram.source", ngram)

    v_first = None
    for i in range(LAYERS):
        name = f"visit{i:02}"
        x = norm(name + ".mixer_norm", residual_mix(name + ".mixer_mix"))
        if i in ATTENTION:
            mixed, v_first = attention(name, x, v_first)
        else:
            mixed = delta(name, x)
        read = gemm(name + ".o", mixed, WIDTH, WIDTH)
        z = norm(name + ".ffn_norm", residual_mix(name + ".ffn_mix", read))
        gate = gemm(name + ".ffn_gate", z, WIDTH, FFN)
        up = gemm(name + ".ffn_up", z, WIDTH, FFN)
        gated = op("SwiGLU", name + ".ffn_product", FFN, gate, up)
        ffn = gemm(name + ".ffn_down", gated, FFN, WIDTH)
        block = op("Add", name + ".result", WIDTH, read, ffn, domain="")
        residual_source(name + ".source", block)

    tail = norm("final_norm", residual_mix("final_mix"))
    logits = gemm("logits", tail, WIDTH, VOCAB, "vocab")
    outputs.append(h.make_tensor_value_info(logits, T.FLOAT, [1, VOCAB]))
    desc = h.make_graph(nodes, "klm_cached_decode", inputs, outputs,
                        initializer=weights.values(), value_info=values)
    return onnx_graph(h.make_model(desc, opset_imports=[h.make_opsetid("", 21), h.make_opsetid(DOMAIN, 1)]))


def _calls(g, head_bits, state_bits):
    """Price all custom calls using N64 service proxies in microseconds."""
    calls = {}
    embedding_bytes = 4104 if head_bits == 8 else 8 * 1032
    lookup_bytes = embedding_bytes
    matrix_entries = DELTA_HEADS * DELTA_DIM**2
    matrix_bytes = matrix_entries * state_bits // 8
    # H1 service envelope: FP32 4 muls and 3 adds/cell, plus 14 cycles for
    # cached workspace, addresses and issue. Half storage rounds and widens
    # at an assumed 12 extra CPU cycles/cell. The computation stays FP32.
    matrix_us = ((4 * 5 + 3 * 3 + 14 + (12 if state_bits == 16 else 0)) * matrix_entries
                 - 6 * WIDTH) / CPU_MHZ
    for node, data in g.nodes(data=True):
        kind = data["op"]
        if kind in ("Input", "Initializer", "Gemm"):
            continue
        a = data["attrs"]
        if kind == "Gather":
            stages = [Stage("embedding_read", "pi", 2 * PI_SETUP_US + embedding_bytes / PI_MB_S),
                      Stage("decode", "cpu", 90)]
        elif kind == "NgramLookup":
            # Store sorted keys on cart and pin the top eight binary-search
            # levels. Every deeper comparison needs its own aligned 8 B DMA.
            probes = a["keys"].bit_length() - INDEX_LEVELS
            row_bytes = 8 * ceil((NGRAM_WIDTH + 2 + 6) / 8)
            lookup_bytes += probes * 8 + row_bytes
            stages = [Stage("key_and_cached_search", "cpu", 4 + INDEX_LEVELS)]
            for i in range(probes):
                stages.extend((Stage(f"probe{i}", "pi", PI_SETUP_US + 8 / PI_MB_S),
                               Stage(f"compare{i}", "cpu", 1)))
            stages.extend((Stage("row", "pi", PI_SETUP_US + row_bytes / PI_MB_S),
                           Stage("decode", "cpu", 14)))
        elif kind == "GroupedCausalAttention":
            work = a["span"] * HEADS * HEAD_DIM
            stages = [Stage("qk", "rsp", work / 14.804),
                      Stage("softmax", "cpu", 24 + a["span"] * HEADS / 4),
                      Stage("av", "rsp", work / 18.102)]
        elif kind == "AttentionResidualMix":
            count = a["completed"] + a["partial"]
            # Full FP32 score dot, softmax and weighted output per source.
            # Price the source arrays from RDRAM, without assuming cache hits.
            mix_us = ((16 * count + 5) * WIDTH / CPU_MHZ + count * WIDTH * 8 / READ_MB_S
                      + 2 * WIDTH * 4 / READ_MB_S + 10 + 2 * count + 125 * a["partial"])
            stages = [Stage("depth_softmax_mix", "cpu", mix_us)]
        elif kind == "ShortCausalConvSiLU":
            conv_us = WIDTH * (TAPS * 8 + 48) / CPU_MHZ
            read_us = WIDTH * (TAPS + TAPS - 1) * 4 / READ_MB_S
            stages = [Stage("conv_silu_and_ring_update", "cpu", conv_us + read_us + WIDTH * 4 / WRITE_MB_S)]
        elif kind == "GDN2RecurrentStep":
            stages = [Stage("normalize_decay_gates", "cpu", WIDTH * (100 + 5 * 48) / CPU_MHZ),
                      Stage("matrix_read", "cpu", matrix_bytes / READ_MB_S),
                      Stage("matrix_update", "cpu", matrix_us),
                      Stage("matrix_write", "cpu", matrix_bytes / WRITE_MB_S)]
        elif kind == "ShortConvAppend":
            stages = []  # Ring write is charged to ShortCausalConvSiLU.
        else:
            cpu_us = {
                "SequenceStep": 40, "NormalizeResidualSource": 125, "RMSNorm": 125, "Add": 80,
                "ValueMix": 55, "QKNormYaRN": 60, "KVAppend": 90, "SigmoidGate": 315,
                "GatedOutputRMSNorm": 440, "SwiGLU": 30 + FFN / 8,
            }
            stages = [Stage(kind, "cpu", cpu_us[kind])]
        calls[node] = stages
    return calls, lookup_bytes


def describe(context, head_bits, *, state_bits=32):
    """Return the graph, priced stages, and byte budgets excluding the PI ring."""
    if type(context) is not int or not 1 <= context <= 512 or head_bits not in (4, 8) or state_bits not in (16, 32):
        raise ValueError("need 1..512 positions, 4/8-bit head, and 16/32-bit matrix storage")
    g = _graph(context)
    g.graph.update(revision=REVISION, context=context, head_bits=head_bits, state_bits=state_bits)
    stages, lookups = _calls(g, head_bits, state_bits)
    count = LAYERS - len(ATTENTION)
    matrix_bytes = DELTA_HEADS * DELTA_DIM**2 * state_bits // 8
    conv_bytes = count * 3 * (TAPS - 1) * WIDTH * 4
    kv = len(ATTENTION) * context * 2 * KV_HEADS * (HEAD_DIM + 2)
    # FP32 projection-input histories, INT8 KV plus FP16 per-vector scale,
    # FP32/current-position depth sources and normalized copies.
    depth_workspace = (LAYERS + 2) * WIDTH * 4 * 2
    yarn_table = context * (HEAD_DIM // 2) * 2 * 4
    document_state = context * 4 + 5 * 4
    first_value = KV_HEADS * HEAD_DIM * 4
    key_bytes = sum(keys * size for _, keys, size in NGRAMS)
    key_cache = ((1 << INDEX_LEVELS) - 1) * sum(size for _, _, size in NGRAMS)
    row_bytes = sum((keys + 1) * (NGRAM_WIDTH + 2) for _, keys, _ in NGRAMS)
    small = sum(4 * prod(d["shape"]) for node, d in g.nodes(data=True)
                if d["op"] == "Initializer" and not d["tensor"].endswith((".keys", ".rows"))
                and not any(g.nodes[user]["op"] == "Gemm" for user in g.successors(node)))
    # Runtime, 640-wide framebuffers and non-PI working space.
    runtime = (2 << 20) + (300 + 128) * 1024 + VOCAB * 4 + 2 * HEADS * context * 4 + context * 128 + 64
    rdram = (runtime + matrix_bytes * count + conv_bytes + kv + depth_workspace + yarn_table
             + document_state + first_value + key_cache + small)
    cart = (1 << 20) + key_bytes + row_bytes + small
    return g, stages, {
        "rdram_bytes": rdram, "cart_fixed_bytes": cart, "lookup_pi_bytes": lookups,
        "embedding_pi_bytes": 4104 if head_bits == 8 else 8 * 1032,
        "matrix_count": count, "matrix_bytes_each": matrix_bytes, "matrix_state_bytes": count * matrix_bytes,
        "matrix_rw_bytes_per_token": 2 * count * matrix_bytes, "matrix_state_bits": state_bits,
        "conv_state_bytes": conv_bytes, "kv_bytes": kv, "depth_workspace_bytes": depth_workspace,
        "yarn_table_bytes": yarn_table, "document_state_bytes": document_state,
        "first_value_bytes": first_value, "ngram_key_cache_bytes": key_cache,
        "ngram_key_cart_bytes": key_bytes, "ngram_row_cart_bytes": row_bytes,
        "small_parameters_bytes": small, "runtime_workspace_bytes": runtime,
        "rdram_spare_with_256k_ring": (8 << 20) - (256 << 10) - rdram,
    }
