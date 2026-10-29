"""HOST-only Student v1 graph interpreter using the qualified Run 2 C kernels."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

from student_v1_manifest import ManifestError, read_manifest
from student_v1_math import (MATH_VERSION, div_rn32, exp_rn32, f32,
                             pow_rn32, sincos_rn32)


class Mat(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_uint), ("cols", ctypes.c_uint),
                ("codes", ctypes.POINTER(ctypes.c_uint8)),
                ("scales", ctypes.POINTER(ctypes.c_uint8))]


class Quant(ctypes.Structure):
    _fields_ = [("act", ctypes.POINTER(ctypes.c_int16)),
                ("sums", ctypes.POINTER(ctypes.c_int32)),
                ("scale", ctypes.c_float), ("cols", ctypes.c_uint)]


def _load_library(path: str | Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.t64_rmsnorm.argtypes = [f32p, f32p, ctypes.c_uint, f32p]
    lib.t64_rmsnorm.restype = None
    lib.t64_quantize_act.argtypes = [f32p, ctypes.c_uint, ctypes.POINTER(Quant)]
    lib.t64_quantize_act.restype = ctypes.c_bool
    lib.t64_gemv_i4_q6_checked.argtypes = [ctypes.POINTER(Mat), ctypes.POINTER(Quant),
                                           ctypes.POINTER(ctypes.c_int32)]
    lib.t64_gemv_i4_q6_checked.restype = ctypes.c_int
    lib.t64_q6_epilogue.argtypes = [ctypes.c_int32, ctypes.c_float, f32p]
    lib.t64_q6_epilogue.restype = ctypes.c_bool
    lib.t64_router_softmax.argtypes = [f32p, ctypes.c_uint, f32p,
                                      ctypes.POINTER(ctypes.c_uint32), f32p]
    lib.t64_router_softmax.restype = ctypes.c_int
    lib.t64_student_linear_f32.argtypes = [f32p, f32p, ctypes.c_uint,
                                           ctypes.c_uint, ctypes.c_uint, f32p]
    lib.t64_student_linear_f32.restype = ctypes.c_int
    return lib


def _fp32_bytes(data: bytes) -> list[float]:
    if len(data) % 4:
        raise ManifestError("FP32 tensor has an incomplete element")
    values = [item[0] for item in struct.iter_unpack(">f", data)]
    if not all(math.isfinite(v) for v in values):
        raise ManifestError("FP32 tensor contains a non-finite value")
    return [0.0 if v == 0.0 else v for v in values]


def _tensor_map(root: Path, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tensors = manifest["tensors"]
    return {tensor["name"]: tensor for tensor in tensors}


def _read_tensor_bytes(root: Path, relative: str) -> bytes:
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path.read_bytes()


def _hash_f32(values: list[float]) -> str:
    payload = b"".join(struct.pack(">f", 0.0 if x == 0.0 else x) for x in values)
    return hashlib.sha256(payload).hexdigest()


def _project_q15(source: list[float], tensor: dict[str, Any], root: Path,
                 lib: ctypes.CDLL) -> list[float]:
    cols = len(source)
    rows, matrix_cols = tensor["logical_shape"]
    if matrix_cols != cols:
        raise ManifestError(f"{tensor['name']} input width does not match its activation")
    source_c = (ctypes.c_float * cols)(*source)
    padded = ((cols + 63) // 64) * 64
    activation = (ctypes.c_int16 * padded)()
    sums = (ctypes.c_int32 * (padded // 64))()
    quant = Quant(activation, sums, 0.0, cols)
    if not lib.t64_quantize_act(source_c, cols, ctypes.byref(quant)):
        raise ArithmeticError(f"qualified Run 2 activation quantizer rejected {tensor['name']}")

    code_bytes = _read_tensor_bytes(root, tensor["code_file"])
    scale_bytes = _read_tensor_bytes(root, tensor["scale_file"])
    code_buffer = ctypes.create_string_buffer(code_bytes)
    scale_buffer = ctypes.create_string_buffer(scale_bytes)
    matrix = Mat(rows, cols,
                 ctypes.cast(code_buffer, ctypes.POINTER(ctypes.c_uint8)),
                 ctypes.cast(scale_buffer, ctypes.POINTER(ctypes.c_uint8)))
    scores = (ctypes.c_int32 * rows)()
    status = lib.t64_gemv_i4_q6_checked(ctypes.byref(matrix), ctypes.byref(quant), scores)
    if status != 0:
        raise ArithmeticError(f"qualified Run 2 Q6 GEMV rejected {tensor['name']}: {status}")
    result_c = (ctypes.c_float * rows)()
    for row in range(rows):
        result_row = ctypes.cast(
            ctypes.byref(result_c, row * ctypes.sizeof(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_float))
        if not lib.t64_q6_epilogue(scores[row], quant.scale, result_row):
            raise ArithmeticError(f"qualified Run 2 Q6 epilogue rejected {tensor['name']} row {row}")
    return [0.0 if result_c[i] == 0.0 else float(result_c[i]) for i in range(rows)]


def run_embedding_norm_qkv(manifest_path: str | Path,
                           primitive_library: str | Path,
                           token_id: int = 0) -> dict[str, Any]:
    """Run one synthetic token through embedding, RMSNorm and Q/K/V projections."""
    manifest_path = Path(manifest_path).resolve()
    manifest = read_manifest(manifest_path)
    root = manifest_path.parent
    tensors = _tensor_map(root, manifest)
    lib = _load_library(primitive_library)

    embedding_tensor = tensors["embedding_table"]
    gamma_tensor = tensors["attn_norm_gamma"]
    embedding_table = _fp32_bytes(_read_tensor_bytes(root, embedding_tensor["file"]))
    gamma = _fp32_bytes(_read_tensor_bytes(root, gamma_tensor["file"]))
    rows, width = embedding_tensor["shape"]
    if width != 512 or len(embedding_table) != rows * width or len(gamma) != 512:
        raise ManifestError("Run 3a fixture requires a 512-wide embedding table and RMSNorm scale")
    if token_id < 0 or token_id >= rows:
        raise ManifestError("embedding token id is outside the synthetic table")
    embedding = embedding_table[token_id * width:(token_id + 1) * width]
    embedding_c = (ctypes.c_float * 512)(*embedding)
    gamma_c = (ctypes.c_float * 512)(*gamma)
    normalized_c = (ctypes.c_float * 512)()
    lib.t64_rmsnorm(embedding_c, gamma_c, 512, normalized_c)
    normalized = [0.0 if normalized_c[i] == 0.0 else float(normalized_c[i])
                  for i in range(512)]

    hashes = {"embedding": _hash_f32(embedding), "rmsnorm": _hash_f32(normalized)}
    outputs: dict[str, list[float]] = {"embedding": embedding, "rmsnorm": normalized}
    for name in ("q_proj", "k_proj", "v_proj"):
        tensor = tensors[name]
        result = _project_q15(normalized, tensor, root, lib)
        outputs[name] = result
        hashes[name] = _hash_f32(result)

    return {"outputs": outputs, "sha256": hashes,
            "run2_math_version": "student-v1-host-libm-expf-1",
            "evidence": "HOST / ANALYTIC / UNCLEAN"}


class Binary32KVWindow:
    """Simple append-only CPU key/value oracle, bounded to 256 visible entries."""

    def __init__(self, capacity: int = 256) -> None:
        if capacity != 256:
            raise ValueError("Student v1 visible window is fixed at 256 positions")
        self.capacity = capacity
        self._entries: list[tuple[int, list[float], list[float]]] = []

    def append(self, position: int, key: list[float], value: list[float]) -> None:
        if position != len(self._entries):
            raise ValueError("Run 3b wrapper accepts only the initial absolute-position prefix")
        if len(self._entries) >= self.capacity:
            raise OverflowError("Run 3b stops before absolute-position rollover (Run 4)")
        if len(key) != 128 or len(value) != 128:
            raise ValueError("grouped-query K/V state must contain two 64-wide heads")
        self._entries.append((position, list(key), list(value)))

    def visible(self, position: int) -> list[tuple[int, list[float], list[float]]]:
        if not self._entries or self._entries[-1][0] != position:
            raise ValueError("attention must follow an appended current key/value")
        return self._entries[max(0, len(self._entries) - self.capacity):]

    def __len__(self) -> int:
        return len(self._entries)


def _rope(vector: list[float], heads: int, position: int) -> list[float]:
    if len(vector) != heads * 64:
        raise ValueError("RoPE input must contain complete 64-wide heads")
    result = list(vector)
    for head in range(heads):
        base = head * 64
        for i in range(32):
            exponent = f32((2.0 * i) / 64.0)
            denominator = pow_rn32(10000.0, exponent)
            frequency = div_rn32(1.0, denominator)
            angle = f32(float(position) * frequency)
            sine, cosine = sincos_rn32(angle)
            left = vector[base + i]
            right = vector[base + i + 32]
            first = f32(f32(left * cosine) - f32(right * sine))
            second = f32(f32(right * cosine) + f32(left * sine))
            result[base + i] = 0.0 if first == 0.0 else first
            result[base + i + 32] = 0.0 if second == 0.0 else second
    return result


def run_attention_step(query: list[float], key: list[float], value: list[float],
                       position: int, state: Binary32KVWindow) -> dict[str, Any]:
    """One 8-query/2-KV-head GQA step over the visible binary32 prefix."""
    if len(query) != 512:
        raise ValueError("query must contain eight 64-wide heads")
    rotated_query = _rope(query, 8, position)
    rotated_key = _rope(key, 2, position)
    state.append(position, rotated_key, value)
    visible = state.visible(position)

    scores: list[float] = []
    probabilities: list[float] = []
    output: list[float] = []
    for query_head in range(8):
        kv_head = query_head // 4
        query_base = query_head * 64
        kv_base = kv_head * 64
        head_scores: list[float] = []
        for _, stored_key, _ in visible:
            dot = 0.0
            for feature in range(64):
                product = f32(rotated_query[query_base + feature]
                              * stored_key[kv_base + feature])
                dot = f32(dot + product)
            head_scores.append(f32(dot * 0.125))
        highest = max(head_scores)
        exps = [exp_rn32(f32(score - highest)) for score in head_scores]
        denominator = 0.0
        for term in exps:
            denominator = f32(denominator + term)
        head_probabilities = [div_rn32(term, denominator) for term in exps]
        scores.extend(head_scores)
        probabilities.extend(0.0 if p == 0.0 else p for p in head_probabilities)
        for feature in range(64):
            total = 0.0
            for visible_index, (_, _, stored_value) in enumerate(visible):
                product = f32(head_probabilities[visible_index]
                              * stored_value[kv_base + feature])
                total = f32(total + product)
            output.append(0.0 if total == 0.0 else total)

    return {
        "rope_query": rotated_query,
        "rope_key": rotated_key,
        "scores": scores,
        "probabilities": probabilities,
        "attention_output": output,
        "sha256": {
            "rope_query": _hash_f32(rotated_query),
            "rope_key": _hash_f32(rotated_key),
            "scores": _hash_f32(scores),
            "probabilities": _hash_f32(probabilities),
            "attention_output": _hash_f32(output),
        },
        "math_version": MATH_VERSION,
        "visible_positions": [entry[0] for entry in visible],
        "evidence": "HOST / ANALYTIC / UNCLEAN",
    }


def _attention_single(query: list[float], rotated_key: list[float],
                      stored_value: list[float]) -> dict[str, Any]:
    """Single visible token used by the 20-step fixture; K/V are layer-shared."""
    rotated_query = _rope(query, 8, 0)
    scores: list[float] = []
    probabilities: list[float] = []
    output: list[float] = []
    for query_head in range(8):
        kv_head = query_head // 4
        qb = query_head * 64
        kb = kv_head * 64
        dot = 0.0
        for feature in range(64):
            dot = f32(dot + f32(rotated_query[qb + feature] * rotated_key[kb + feature]))
        scores.append(f32(dot * 0.125))
        probabilities.append(1.0)
        output.extend(stored_value[kb:kb + 64])
    return {"attention_output": output, "scores": scores,
            "probabilities": probabilities,
            "sha256": {"attention_output": _hash_f32(output),
                       "scores": _hash_f32(scores),
                       "probabilities": _hash_f32(probabilities)}}


class LookaheadRouteState:
    """Carry only committed early vectors between serial token calls."""

    def __init__(self, default_source: list[float]) -> None:
        self._default = list(default_source)
        self._committed: list[float] | None = None
        self._pending: list[float] | None = None

    def source(self) -> list[float]:
        return list(self._default if self._committed is None else self._committed)

    def stage_early(self, early_source: list[float]) -> None:
        if not all(math.isfinite(x) for x in early_source):
            raise ValueError("lookahead source must be finite binary32")
        self._pending = [0.0 if x == 0.0 else f32(x) for x in early_source]

    def commit(self) -> None:
        if self._pending is None:
            raise ValueError("no staged lookahead source to commit")
        self._committed = self._pending
        self._pending = None

    def abort(self) -> None:
        self._pending = None


def router_logits(source: list[float], weights: list[float],
                  experts: int = 10) -> list[float]:
    if len(weights) != experts * len(source) or not source:
        raise ValueError("router weight shape does not match its source")
    logits = []
    for expert in range(experts):
        total = 0.0
        offset = expert * len(source)
        for index, value in enumerate(source):
            product = f32(value * weights[offset + index])
            total = f32(total + product)
        if not math.isfinite(total):
            raise ValueError("router produced a non-finite logit")
        logits.append(0.0 if total == 0.0 else total)
    return logits


def router_softmax(logits: list[float], *, backend: str = "contract",
                   primitive_library: str | Path | None = None
                   ) -> tuple[list[float], int, float, str]:
    """Stable top-1 softmax; contract math is default, host expf is opt-in."""
    if backend == "host-libm-expf":
        if primitive_library is None:
            raise ValueError("host-libm-expf requires the qualified Run 2 library")
        lib = _load_library(primitive_library)
        count = len(logits)
        logits_c = (ctypes.c_float * count)(*logits)
        probabilities = (ctypes.c_float * count)()
        selected = ctypes.c_uint32(0xFFFFFFFF)
        raw_gate = ctypes.c_float(0.0)
        status = lib.t64_router_softmax(logits_c, count, probabilities,
                                        ctypes.byref(selected), ctypes.byref(raw_gate))
        if status != 0:
            raise ArithmeticError(f"host-libm-expf router returned status {status}")
        values = [0.0 if probabilities[i] == 0.0 else float(probabilities[i])
                  for i in range(count)]
        return values, selected.value, float(raw_gate.value), "student-v1-host-libm-expf-1"
    if backend != "contract":
        raise ValueError(f"unknown router exponential backend: {backend}")
    if not logits or not all(math.isfinite(x) for x in logits):
        raise ValueError("router logits must be finite and non-empty")
    selected = 0
    maximum = logits[0]
    for expert in range(1, len(logits)):
        if logits[expert] > maximum:
            maximum = logits[expert]
            selected = expert
    exponentials = [exp_rn32(f32(x - maximum)) for x in logits]
    denominator = 0.0
    for value in exponentials:
        denominator = f32(denominator + value)
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise ArithmeticError("router softmax normalization failed")
    probabilities = [div_rn32(value, denominator) for value in exponentials]
    return probabilities, selected, probabilities[selected], MATH_VERSION


def _rmsnorm_qualified(source: list[float], gamma: list[float], lib: ctypes.CDLL) -> list[float]:
    if len(source) != len(gamma):
        raise ValueError("RMSNorm input and scale shapes differ")
    count = len(source)
    source_c = (ctypes.c_float * count)(*source)
    gamma_c = (ctypes.c_float * count)(*gamma)
    result_c = (ctypes.c_float * count)()
    lib.t64_rmsnorm(source_c, gamma_c, count, result_c)
    return [0.0 if result_c[i] == 0.0 else float(result_c[i]) for i in range(count)]


def _swiglu(gate: list[float], up: list[float]) -> list[float]:
    if len(gate) != len(up):
        raise ValueError("SwiGLU gate and up shapes differ")
    result = []
    for g, u in zip(gate, up):
        negative = f32(-g)
        exponential = exp_rn32(negative)
        denominator = f32(1.0 + exponential)
        silu = div_rn32(g, denominator)
        product = f32(silu * u)
        result.append(0.0 if product == 0.0 else product)
    return result


def _read_fp32_tensor(root: Path, tensor: dict[str, Any]) -> list[float]:
    return _fp32_bytes(_read_tensor_bytes(root, tensor["file"]))


def linear_f32_c(inputs: list[float], weights: list[float], tokens: int,
                 input_width: int, output_width: int,
                 primitive_library: str | Path) -> list[float]:
    if len(inputs) != tokens * input_width or len(weights) != output_width * input_width:
        raise ValueError("linear fixture arrays do not match their declared dimensions")
    input_c = (ctypes.c_float * len(inputs))(*inputs)
    weight_c = (ctypes.c_float * len(weights))(*weights)
    output_c = (ctypes.c_float * (tokens * output_width))()
    lib = _load_library(primitive_library)
    ok = lib.t64_student_linear_f32(input_c, weight_c, tokens,
                                    input_width, output_width, output_c)
    if not ok:
        raise ArithmeticError("portable output-major linear rejected the fixture")
    return [0.0 if output_c[i] == 0.0 else float(output_c[i])
            for i in range(tokens * output_width)]


def run_resident_20(manifest_path: str | Path,
                    primitive_library: str | Path) -> dict[str, Any]:
    """Run one token through ten physical layers and their two effective loops."""
    manifest_path = Path(manifest_path).resolve()
    manifest = read_manifest(manifest_path)
    root = manifest_path.parent
    tensors = _tensor_map(root, manifest)
    lib = _load_library(primitive_library)

    embedding = _fp32_bytes(_read_tensor_bytes(root, tensors["embedding_table"]["file"]))[:512]
    attention_gamma = _read_fp32_tensor(root, tensors["attn_norm_gamma"])
    ffn_gamma = _read_fp32_tensor(root, tensors["ffn_norm_gamma"])
    default_source = _read_fp32_tensor(root, tensors["default_route_vector"])
    router_weights = _read_fp32_tensor(root, tensors["router_weights"])
    route_state = LookaheadRouteState(default_source)
    residual = embedding
    trace: list[dict[str, Any]] = []
    all_routes: list[dict[str, Any]] = []
    effective_step = 0

    for group in range(5):
        for physical_layer in range(2):
            layer_id = group * 2 + physical_layer
            source = route_state.source()
            logits = router_logits(source, router_weights)
            probabilities, selected, raw_gate, math_version = router_softmax(logits)
            all_routes.append({"layer": layer_id, "expert": selected,
                               "raw_gate_bits": struct.unpack(">I", struct.pack(">f", raw_gate))[0],
                               "probabilities_sha256": _hash_f32(probabilities),
                               "logits_sha256": _hash_f32(logits)})
            expert_prefix = f"expert_{selected}_"
            stored_key: list[float] | None = None
            stored_value: list[float] | None = None

            for loop in range(2):
                attention_norm = _rmsnorm_qualified(residual, attention_gamma, lib)
                query = _project_q15(attention_norm, tensors["q_proj"], root, lib)
                if loop == 0:
                    key = _project_q15(attention_norm, tensors["k_proj"], root, lib)
                    value = _project_q15(attention_norm, tensors["v_proj"], root, lib)
                    stored_key = _rope(key, 2, 0)
                    stored_value = value
                if stored_key is None or stored_value is None:
                    raise RuntimeError("loop-shared K/V was not initialized")
                attention = _attention_single(query, stored_key, stored_value)
                residual = [f32(residual[i] + attention["attention_output"][i])
                            for i in range(512)]

                normalized = _rmsnorm_qualified(residual, ffn_gamma, lib)
                shared_gate = _project_q15(normalized, tensors["shared_gate_proj"], root, lib)
                shared_up = _project_q15(normalized, tensors["shared_up_proj"], root, lib)
                shared_hidden = _swiglu(shared_gate, shared_up)
                shared_down = _project_q15(shared_hidden, tensors["shared_down_proj"], root, lib)

                expert_gate = _project_q15(normalized, tensors[expert_prefix + "gate_proj"], root, lib)
                expert_up = _project_q15(normalized, tensors[expert_prefix + "up_proj"], root, lib)
                expert_hidden = _swiglu(expert_gate, expert_up)
                expert_down = _project_q15(expert_hidden, tensors[expert_prefix + "down_proj"], root, lib)

                routed = [f32(value * raw_gate) for value in expert_down]
                ffn_output = [f32(shared_down[i] + routed[i]) for i in range(512)]
                residual = [f32(residual[i] + ffn_output[i]) for i in range(512)]
                trace.append({
                    "step": effective_step, "group": group,
                    "physical_layer": physical_layer, "loop": loop,
                    "route_expert": selected, "raw_gate_bits": all_routes[-1]["raw_gate_bits"],
                    "attention_sha256": attention["sha256"]["attention_output"],
                    "norm_sha256": _hash_f32(normalized),
                    "shared_gate_sha256": _hash_f32(shared_gate),
                    "shared_up_sha256": _hash_f32(shared_up),
                    "shared_hidden_sha256": _hash_f32(shared_hidden),
                    "shared_sha256": _hash_f32(shared_down),
                    "expert_gate_sha256": _hash_f32(expert_gate),
                    "expert_up_sha256": _hash_f32(expert_up),
                    "expert_hidden_sha256": _hash_f32(expert_hidden),
                    "expert_sha256": _hash_f32(expert_down),
                    "routed_sha256": _hash_f32(routed),
                    "residual_sha256": _hash_f32(residual),
                })
                effective_step += 1

    return {
        "effective_steps": effective_step,
        "route_entries": all_routes,
        "trace": trace,
        "residual": residual,
        "residual_sha256": _hash_f32(residual),
        "math_version": math_version,
        "evidence": "HOST / ANALYTIC / UNCLEAN",
    }


def run_scale_route_fixture(manifest_path: str | Path,
                            primitive_library: str | Path) -> dict[str, Any]:
    """Route the next token from token zero's early attention-plus-shared-FFN output."""
    manifest_path = Path(manifest_path).resolve()
    manifest = read_manifest(manifest_path)
    root = manifest_path.parent
    tensors = _tensor_map(root, manifest)
    lib = _load_library(primitive_library)
    token = run_embedding_norm_qkv(manifest_path, primitive_library, 0)["outputs"]
    state = Binary32KVWindow()
    attention = run_attention_step(token["q_proj"], token["k_proj"], token["v_proj"], 0, state)
    residual = [f32(token["embedding"][i] + attention["attention_output"][i])
                for i in range(512)]
    ffn_gamma = _read_fp32_tensor(root, tensors["ffn_norm_gamma"])
    normalized = _rmsnorm_qualified(residual, ffn_gamma, lib)
    gate = _project_q15(normalized, tensors["shared_gate_proj"], root, lib)
    up = _project_q15(normalized, tensors["shared_up_proj"], root, lib)
    hidden = _swiglu(gate, up)
    shared = _project_q15(hidden, tensors["shared_down_proj"], root, lib)
    after_shared = [f32(residual[i] + shared[i]) for i in range(512)]
    early_source = _rmsnorm_qualified(after_shared, ffn_gamma, lib)
    weights = _read_fp32_tensor(root, tensors["router_weights"])
    logits = router_logits(early_source, weights)
    probabilities, selected, raw_gate, version = router_softmax(logits)
    return {
        "early_source_sha256": _hash_f32(early_source),
        "shared_ffn_sha256": _hash_f32(shared),
        "logits_sha256": _hash_f32(logits),
        "probabilities_sha256": _hash_f32(probabilities),
        "expert": selected,
        "raw_gate_bits": struct.unpack(">I", struct.pack(">f", raw_gate))[0],
        "math_version": version,
        "evidence": "HOST / ANALYTIC / UNCLEAN",
    }


def sha256_f32(values: list[float]) -> str:
    """Stable big-endian binary32 fixture hash helper."""
    return _hash_f32(values)
