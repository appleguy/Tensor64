"""Independent scalar oracle for the Run 3a synthetic fixture; never imports the interpreter."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from decimal import Decimal, localcontext
from pathlib import Path


def _f32(value: float) -> float:
    return struct.unpack(">f", struct.pack(">f", value))[0]


def _contract_exp_rn32(value: float) -> float:
    """Independent high-precision scalar evaluation of mathematical exp_RN32."""
    with localcontext() as context:
        context.prec = 120
        exact_input = Decimal.from_float(_f32(value))
        decimal_result = exact_input.exp()
        return _f32(float(decimal_result))


def _read_bound(root: Path, tensor: dict, file_key: str, hash_key: str) -> bytes:
    payload = (root / tensor[file_key]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != tensor[hash_key]:
        raise ValueError(f"synthetic artifact hash mismatch: {tensor['name']}")
    return payload


def _floats(payload: bytes) -> list[float]:
    result = [value[0] for value in struct.iter_unpack(">f", payload)]
    if not all(math.isfinite(value) for value in result):
        raise ValueError("non-finite oracle input")
    return [0.0 if value == 0.0 else value for value in result]


def _decode_code(payload: bytes, rows: int, row: int, col: int) -> int:
    tile = (col // 64) * (rows // 8) + row // 8
    offset = tile * 256 + ((col % 64) // 4) * 16 + (row % 8) * 2
    pair = (payload[offset] << 8) | payload[offset + 1]
    return ((pair >> (4 * (col % 4))) & 15) - 8


def _rmsnorm(source: list[float], gamma: list[float]) -> list[float]:
    squares = 0.0
    for value in source:
        squares = _f32(squares + _f32(value * value))
    mean = _f32(squares / 512.0)
    denominator = _f32(mean + _f32(1.0e-6))
    inverse = _f32(1.0 / _f32(math.sqrt(denominator)))
    result = []
    for i, value in enumerate(source):
        scaled = _f32(value * inverse)
        answer = _f32(scaled * gamma[i])
        result.append(0.0 if answer == 0.0 else answer)
    return result


def _quantize(source: list[float]) -> tuple[list[int], float]:
    peak = 1.0e-8
    for value in source:
        peak = max(peak, abs(value))
    scale = _f32(peak / 8191.0)
    inverse = _f32(1.0 / scale)
    codes = []
    for value in source:
        product = _f32(value * inverse)
        code = round(product)
        codes.append(max(-8191, min(8191, code)))
    return codes, scale


def _project(source: list[float], tensor: dict, root: Path,
             activation: list[int], activation_scale: float) -> list[float]:
    codes = _read_bound(root, tensor, "code_file", "code_sha256")
    scales = _read_bound(root, tensor, "scale_file", "scale_sha256")
    rows, logical_cols = tensor["logical_shape"]
    storage_cols = tensor["storage_shape"][1]
    if logical_cols != len(activation) or storage_cols != logical_cols:
        raise ValueError("oracle synthetic fixture shape mismatch")
    groups = (logical_cols + 63) // 64
    result = []
    output_factor = _f32(activation_scale / 64.0)
    for row in range(rows):
        total = 0
        for group in range(groups):
            dot = 0
            first = group * 64
            last = min(logical_cols, first + 64)
            for col in range(first, last):
                dot += _decode_code(codes, rows, row, col) * activation[col]
            scale_offset = (group * (rows // 8) + row // 8) * 2
            scale_q15 = int.from_bytes(scales[scale_offset:scale_offset + 2], "big")
            total += (dot * scale_q15) // 512
        if not -(1 << 31) <= total < (1 << 31):
            raise OverflowError("Q6 score exceeds signed int32")
        value = _f32(_f32(float(total)) * output_factor)
        result.append(0.0 if value == 0.0 else value)
    return result


def _hash(values: list[float]) -> str:
    content = b"".join(struct.pack(">f", 0.0 if value == 0.0 else value)
                       for value in values)
    return hashlib.sha256(content).hexdigest()


def _rope_oracle(values: list[float], heads: int, position: int) -> list[float]:
    result = list(values)
    for head in range(heads):
        offset = head * 64
        for i in range(32):
            exponent = _f32((2.0 * i) / 64.0)
            denominator = _f32(math.pow(10000.0, exponent))
            frequency = _f32(1.0 / denominator)
            angle = _f32(float(position) * frequency)
            sine = _f32(math.sin(angle))
            cosine = _f32(math.cos(angle))
            left = values[offset + i]
            right = values[offset + i + 32]
            result[offset + i] = _f32(_f32(left * cosine) - _f32(right * sine))
            result[offset + i + 32] = _f32(_f32(right * cosine) + _f32(left * sine))
    return [0.0 if value == 0.0 else value for value in result]


def evaluate_attention(manifest_path: str | Path, steps: int = 4) -> dict[str, str]:
    """Separate scalar reference for the first four binary32 GQA positions."""
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = {tensor["name"]: tensor for tensor in manifest["tensors"]}
    table = _floats(_read_bound(root, tensors["embedding_table"], "file", "sha256"))
    gamma = _floats(_read_bound(root, tensors["attn_norm_gamma"], "file", "sha256"))
    width = tensors["embedding_table"]["shape"][1]
    rows = len(table) // width
    if not 1 <= steps <= min(rows, 4):
        raise ValueError("the analytic attention fixture covers one to four initial positions")
    state: list[tuple[list[float], list[float]]] = []
    hashes: dict[str, str] = {}
    for position in range(steps):
        embedding = table[position * width:(position + 1) * width]
        normalized = _rmsnorm(embedding, gamma)
        activation, activation_scale = _quantize(normalized)
        query = _project(normalized, tensors["q_proj"], root, activation, activation_scale)
        key = _project(normalized, tensors["k_proj"], root, activation, activation_scale)
        value = _project(normalized, tensors["v_proj"], root, activation, activation_scale)
        query = _rope_oracle(query, 8, position)
        key = _rope_oracle(key, 2, position)
        state.append((key, value))

        scores: list[float] = []
        probabilities: list[float] = []
        output: list[float] = []
        for query_head in range(8):
            kv_head = query_head // 4
            qb = query_head * 64
            kb = kv_head * 64
            head_scores = []
            for stored_key, _ in state:
                dot = 0.0
                for feature in range(64):
                    dot = _f32(dot + _f32(query[qb + feature] * stored_key[kb + feature]))
                head_scores.append(_f32(dot * 0.125))
            maximum = max(head_scores)
            exponentials = [_contract_exp_rn32(_f32(score - maximum)) for score in head_scores]
            denominator = 0.0
            for term in exponentials:
                denominator = _f32(denominator + term)
            head_probabilities = [_f32(term / denominator) for term in exponentials]
            scores.extend(head_scores)
            probabilities.extend(head_probabilities)
            for feature in range(64):
                total = 0.0
                for index, (_, stored_value) in enumerate(state):
                    total = _f32(total + _f32(head_probabilities[index]
                                              * stored_value[kb + feature]))
                output.append(total)
        hashes[f"pos{position}.rope_query"] = _hash(query)
        hashes[f"pos{position}.rope_key"] = _hash(key)
        hashes[f"pos{position}.scores"] = _hash(scores)
        hashes[f"pos{position}.probabilities"] = _hash(probabilities)
        hashes[f"pos{position}.attention_output"] = _hash(output)
    return hashes


def evaluate_linear_fixture(fixture_path: str | Path) -> dict[str, object]:
    fixture = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    input_width = fixture["input_width"]
    output_width = fixture["output_width"]
    weights = [_f32(value) for value in fixture["weights_output_major"]]
    result: dict[str, object] = {}
    for label, token_inputs in (("singleton", fixture["singleton_inputs"]),
                                ("multi_token", fixture["multi_token_inputs"])):
        inputs = [_f32(value) for value in token_inputs]
        tokens = len(inputs) // input_width
        outputs = []
        for token in range(tokens):
            for row in range(output_width):
                accumulator = 0.0
                for col in range(input_width):
                    product = _f32(inputs[token * input_width + col]
                                    * weights[row * input_width + col])
                    accumulator = _f32(accumulator + product)
                outputs.append(0.0 if accumulator == 0.0 else accumulator)
        result[label] = {"outputs": outputs, "sha256": _hash(outputs)}
    return result


def _router_oracle(source: list[float], weights: list[float], experts: int = 10
                   ) -> dict[str, object]:
    logits = []
    for expert in range(experts):
        total = 0.0
        for index, value in enumerate(source):
            product = _f32(value * weights[expert * len(source) + index])
            total = _f32(total + product)
        logits.append(0.0 if total == 0.0 else total)
    best = 0
    maximum = logits[0]
    for expert in range(1, experts):
        if logits[expert] > maximum:
            maximum = logits[expert]
            best = expert
    exponentials = [_contract_exp_rn32(_f32(value - maximum)) for value in logits]
    denominator = 0.0
    for term in exponentials:
        denominator = _f32(denominator + term)
    probabilities = [_f32(value / denominator) for value in exponentials]
    raw_gate = probabilities[best]
    return {
        "logits_sha256": _hash(logits),
        "probabilities_sha256": _hash(probabilities),
        "expert": best,
        "raw_gate_bits": struct.unpack(">I", struct.pack(">f", raw_gate))[0],
    }


def evaluate_router_fixtures() -> dict[str, object]:
    width = 512
    experts = 10
    equal_weights = [0.0] * (experts * width)
    equal = _router_oracle([0.0] * width, equal_weights, experts)

    lookahead_weights = [0.0] * (experts * width)
    lookahead_weights[0] = 1.0
    lookahead_weights[width] = 1.0
    lookahead_weights[width + 1] = 2.0 ** -23
    default = [0.0] * width
    token0_early = [0.0] * width
    token0_early[0] = 1.0
    token1_early = list(token0_early)
    token1_early[1] = 1.0
    return {
        "router-equal-logits-raw-gate": equal,
        "router-near-margin-lookahead-shift": {
            "document_start": _router_oracle(default, lookahead_weights, experts),
            "token1_uses_token0_early": _router_oracle(token0_early, lookahead_weights, experts),
            "token2_after_token1_commit": _router_oracle(token1_early, lookahead_weights, experts),
        },
    }


def _swiglu_oracle(gate: list[float], up: list[float]) -> list[float]:
    result = []
    for g, u in zip(gate, up):
        exponential = _contract_exp_rn32(_f32(-g))
        denominator = _f32(1.0 + exponential)
        silu = _f32(g / denominator)
        value = _f32(silu * u)
        result.append(0.0 if value == 0.0 else value)
    return result


def evaluate_resident_20(manifest_path: str | Path) -> dict[str, object]:
    """Independent scalar 20-step FFN/MoE oracle on the synthetic one-token artifact."""
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = {tensor["name"]: tensor for tensor in manifest["tensors"]}
    embedding_table = _floats(_read_bound(root, tensors["embedding_table"], "file", "sha256"))
    width = tensors["embedding_table"]["shape"][1]
    embedding = embedding_table[:width]
    residual = list(embedding)
    attn_gamma = _floats(_read_bound(root, tensors["attn_norm_gamma"], "file", "sha256"))
    ffn_gamma = _floats(_read_bound(root, tensors["ffn_norm_gamma"], "file", "sha256"))
    route_default = _floats(_read_bound(root, tensors["default_route_vector"], "file", "sha256"))
    router_weights = _floats(_read_bound(root, tensors["router_weights"], "file", "sha256"))
    route = _router_oracle(route_default, router_weights, 10)
    selected = int(route["expert"])
    gate = struct.unpack(">f", struct.pack(">I", int(route["raw_gate_bits"])))[0]
    expert_prefix = f"expert_{selected}_"
    traces: list[dict[str, object]] = []
    route_entries: list[dict[str, object]] = []
    step = 0
    for group in range(5):
        for physical_layer in range(2):
            layer = group * 2 + physical_layer
            route_entries.append({"layer": layer, **route})
            stored_key: list[float] | None = None
            stored_value: list[float] | None = None
            for loop in range(2):
                attn_norm = _rmsnorm(residual, attn_gamma)
                query = _project(attn_norm, tensors["q_proj"], root, *_quantize(attn_norm))
                if loop == 0:
                    key = _project(attn_norm, tensors["k_proj"], root, *_quantize(attn_norm))
                    stored_key = _rope_oracle(key, 2, 0)
                    stored_value = _project(attn_norm, tensors["v_proj"], root,
                                             *_quantize(attn_norm))
                if stored_key is None or stored_value is None:
                    raise RuntimeError("oracle loop-shared K/V was not initialized")
                query = _rope_oracle(query, 8, 0)
                attention_output: list[float] = []
                for query_head in range(8):
                    kv_head = query_head // 4
                    qb = query_head * 64
                    kb = kv_head * 64
                    dot = 0.0
                    for feature in range(64):
                        dot = _f32(dot + _f32(query[qb + feature] * stored_key[kb + feature]))
                    score = _f32(dot * 0.125)
                    exponential = _contract_exp_rn32(_f32(score - score))
                    probability = _f32(exponential / exponential)
                    for feature in range(64):
                        attention_output.append(_f32(probability * stored_value[kb + feature]))
                residual = [_f32(residual[i] + attention_output[i]) for i in range(512)]

                normalized = _rmsnorm(residual, ffn_gamma)
                shared_gate = _project(normalized, tensors["shared_gate_proj"], root,
                                       *_quantize(normalized))
                shared_up = _project(normalized, tensors["shared_up_proj"], root,
                                     *_quantize(normalized))
                shared_hidden = _swiglu_oracle(shared_gate, shared_up)
                shared_down = _project(shared_hidden, tensors["shared_down_proj"], root,
                                       *_quantize(shared_hidden))
                expert_gate = _project(normalized, tensors[expert_prefix + "gate_proj"], root,
                                       *_quantize(normalized))
                expert_up = _project(normalized, tensors[expert_prefix + "up_proj"], root,
                                     *_quantize(normalized))
                expert_hidden = _swiglu_oracle(expert_gate, expert_up)
                expert_down = _project(expert_hidden, tensors[expert_prefix + "down_proj"], root,
                                       *_quantize(expert_hidden))
                routed = [_f32(value * gate) for value in expert_down]
                ffn_output = [_f32(shared_down[i] + routed[i]) for i in range(512)]
                residual = [_f32(residual[i] + ffn_output[i]) for i in range(512)]
                traces.append({
                    "step": step, "group": group, "physical_layer": physical_layer,
                    "loop": loop, "route_expert": selected,
                    "raw_gate_bits": int(route["raw_gate_bits"]),
                    "attention_sha256": _hash(attention_output),
                    "norm_sha256": _hash(normalized),
                    "shared_gate_sha256": _hash(shared_gate),
                    "shared_up_sha256": _hash(shared_up),
                    "shared_hidden_sha256": _hash(shared_hidden),
                    "shared_sha256": _hash(shared_down),
                    "expert_gate_sha256": _hash(expert_gate),
                    "expert_up_sha256": _hash(expert_up),
                    "expert_hidden_sha256": _hash(expert_hidden),
                    "expert_sha256": _hash(expert_down),
                    "routed_sha256": _hash(routed),
                    "residual_sha256": _hash(residual),
                })
                step += 1
    return {
        "effective_steps": step,
        "route_entries": route_entries,
        "trace": traces,
        "residual": residual,
        "residual_sha256": _hash(residual),
        "evidence": "HOST / ANALYTIC / UNCLEAN",
    }


def evaluate_scale_route_fixture(manifest_path: str | Path) -> dict[str, object]:
    """Independent scale-route path from packed projections to the shifted router source."""
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = {tensor["name"]: tensor for tensor in manifest["tensors"]}
    table = _floats(_read_bound(root, tensors["embedding_table"], "file", "sha256"))
    width = tensors["embedding_table"]["shape"][1]
    embedding = table[:width]
    gamma = _floats(_read_bound(root, tensors["attn_norm_gamma"], "file", "sha256"))
    normalized = _rmsnorm(embedding, gamma)
    activation, activation_scale = _quantize(normalized)
    query = _project(normalized, tensors["q_proj"], root, activation, activation_scale)
    key = _project(normalized, tensors["k_proj"], root, activation, activation_scale)
    value = _project(normalized, tensors["v_proj"], root, activation, activation_scale)
    query = _rope_oracle(query, 8, 0)
    key = _rope_oracle(key, 2, 0)
    attended: list[float] = []
    for query_head in range(8):
        kv_head = query_head // 4
        qb, kb = query_head * 64, kv_head * 64
        dot = 0.0
        for feature in range(64):
            dot = _f32(dot + _f32(query[qb + feature] * key[kb + feature]))
        score = _f32(dot * 0.125)
        exp_value = _contract_exp_rn32(_f32(score - score))
        probability = _f32(exp_value / exp_value)
        attended.extend(_f32(probability * value[kb + feature]) for feature in range(64))
    residual = [_f32(embedding[i] + attended[i]) for i in range(512)]

    ffn_gamma = _floats(_read_bound(root, tensors["ffn_norm_gamma"], "file", "sha256"))
    normed_ffn = _rmsnorm(residual, ffn_gamma)
    gate, scale = _quantize(normed_ffn)
    shared_gate = _project(normed_ffn, tensors["shared_gate_proj"], root, gate, scale)
    shared_up = _project(normed_ffn, tensors["shared_up_proj"], root, gate, scale)
    hidden = _swiglu_oracle(shared_gate, shared_up)
    hidden_codes, hidden_scale = _quantize(hidden)
    shared = _project(hidden, tensors["shared_down_proj"], root, hidden_codes, hidden_scale)
    after_shared = [_f32(residual[i] + shared[i]) for i in range(512)]
    early_source = _rmsnorm(after_shared, ffn_gamma)
    router_weights = _floats(_read_bound(root, tensors["router_weights"], "file", "sha256"))
    route = _router_oracle(early_source, router_weights, 10)
    return {
        "early_source_sha256": _hash(early_source),
        "shared_ffn_sha256": _hash(shared),
        "logits_sha256": route["logits_sha256"],
        "probabilities_sha256": route["probabilities_sha256"],
        "expert": route["expert"],
        "raw_gate_bits": route["raw_gate_bits"],
    }


def evaluate(manifest_path: str | Path, token_id: int = 0) -> dict[str, str]:
    """Compute literal-free scalar outputs from the synthetic serialized artifact."""
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = {tensor["name"]: tensor for tensor in manifest["tensors"]}
    embedding_table = _floats(_read_bound(root, tensors["embedding_table"], "file", "sha256"))
    _, width = tensors["embedding_table"]["shape"]
    rows = len(embedding_table) // width
    if token_id < 0 or token_id >= rows:
        raise ValueError("oracle token id is outside the synthetic table")
    embedding = embedding_table[token_id * width:(token_id + 1) * width]
    gamma = _floats(_read_bound(root, tensors["attn_norm_gamma"], "file", "sha256"))
    normalized = _rmsnorm(embedding, gamma)
    activation, scale = _quantize(normalized)
    outputs = {"embedding": embedding, "rmsnorm": normalized}
    for name in ("q_proj", "k_proj", "v_proj"):
        outputs[name] = _project(normalized, tensors[name], root, activation, scale)
    return {name: _hash(values) for name, values in outputs.items()}


if __name__ == "__main__":
    import sys

    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, indent=2))
