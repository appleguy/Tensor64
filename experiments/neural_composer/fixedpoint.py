"""Versioned INT8 export and integer reference for the event GRU64.

The exporter accepts only the private, weights-only event-GRU checkpoint
schema. Export files and generated C sources contain soundtrack-derived model
weights and must stay in /Volumes/NVM/Tensor64-Private.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

MAGIC = b"T64NCF1\0"
SCHEMA = "t64-neural-composer-fixedpoint-v1"
PRIVATE_ROOT = Path("/Volumes/NVM/Tensor64-Private").resolve()
HIDDEN = 64
EMBED = 16
GATE_Q = 12
HIDDEN_Q = 7
SIGMOID_Q = 15
LUT_MIN_Q12 = -8 * (1 << GATE_Q)
LUT_STEP_Q12 = 1 << (GATE_Q - 6)  # 1/64, inclusive [-8, +8]
LUT_LEN = 1025

RECORD_C_NAMES = {
    "embedding.pitch": "nc_pitch_embedding_q",
    "embedding.run": "nc_run_embedding_q",
    "gru.l0.weight_ih": "nc_gru_w_ih0",
    "gru.l0.exp_ih": "nc_gru_e_ih0",
    "gru.l0.weight_hh": "nc_gru_w_hh0",
    "gru.l0.exp_hh": "nc_gru_e_hh0",
    "gru.l0.bias_ih": "nc_gru_b_ih0",
    "gru.l0.bias_hh": "nc_gru_b_hh0",
    "gru.l1.weight_ih": "nc_gru_w_ih1",
    "gru.l1.exp_ih": "nc_gru_e_ih1",
    "gru.l1.weight_hh": "nc_gru_w_hh1",
    "gru.l1.exp_hh": "nc_gru_e_hh1",
    "gru.l1.bias_ih": "nc_gru_b_ih1",
    "gru.l1.bias_hh": "nc_gru_b_hh1",
    "head.change.weight": "nc_change_w",
    "head.change.exp": "nc_change_e",
    "head.change.bias": "nc_change_b",
    "head.pitch.weight": "nc_pitch_w",
    "head.pitch.exp": "nc_pitch_e",
    "head.pitch.bias": "nc_pitch_b",
    "lut.sigmoid_q15": "nc_sigmoid_lut_q15",
    "lut.tanh_q15": "nc_tanh_lut_q15",
}


def round_away(value: float) -> int:
    """Round to nearest integer, with exact half cases away from zero."""
    return math.floor(value + 0.5) if value >= 0 else -math.floor(-value + 0.5)


def round_shift(value: int, shift: int) -> int:
    """Multiply by 2**shift, rounding right shifts to nearest, ties away."""
    if shift >= 0:
        return int(value) << shift
    divisor = 1 << -shift
    magnitude = abs(int(value))
    result = (magnitude + divisor // 2) // divisor
    return result if value >= 0 else -result


def sat_i32(value: int) -> int:
    return min(0x7FFFFFFF, max(-0x80000000, int(value)))


def _pow2_exponent(max_abs: float) -> int:
    if max_abs == 0.0:
        return -32
    return max(-32, min(31, math.ceil(math.log2(max_abs / 127.0))))


def _tensor_values(state: dict, name: str) -> list[float]:
    tensor = state[name]
    return [float(v) for v in tensor.detach().to(device="cpu").reshape(-1).tolist()]


def _tensor_shape(state: dict, name: str) -> list[int]:
    return [int(v) for v in state[name].shape]


def _quantize_shared(values: list[float], exponent: int) -> list[int]:
    scale = math.ldexp(1.0, exponent)
    return [max(-127, min(127, round_away(v / scale))) for v in values]


def _quantize_rows(values: list[float], shape: list[int]) -> tuple[list[int], list[int]]:
    if len(shape) != 2 or len(values) != shape[0] * shape[1]:
        raise ValueError("expected a flattened 2-D weight matrix")
    width = shape[1]
    q: list[int] = []
    exponents: list[int] = []
    for start in range(0, len(values), width):
        row = values[start:start + width]
        exponent = _pow2_exponent(max(abs(v) for v in row))
        exponents.append(exponent)
        q.extend(_quantize_shared(row, exponent))
    return q, exponents


def _bias_q12(values: list[float]) -> list[int]:
    result = [round_away(v * (1 << GATE_Q)) for v in values]
    if any(v < -0x80000000 or v > 0x7FFFFFFF for v in result):
        raise ValueError("bias is outside signed Q12 int32 range")
    return result


def _lut_values() -> tuple[list[int], list[int]]:
    import math as _math

    sigmoid = []
    tanh = []
    for index in range(LUT_LEN):
        x = -8.0 + index / 64.0
        sigmoid.append(round_away((1.0 / (1.0 + _math.exp(-x))) * (1 << SIGMOID_Q)))
        tanh.append(round_away(_math.tanh(x) * 32767.0))
    return sigmoid, tanh


def _records_from_state(state: dict) -> tuple[list[dict], int]:
    pitch = []
    run = []
    for voice in range(4):
        pitch_name = f"pitch_embedding.{voice}.weight"
        run_name = f"run_embedding.{voice}.weight"
        if _tensor_shape(state, pitch_name) != [128, EMBED]:
            raise ValueError(f"unexpected pitch embedding shape: {pitch_name}")
        if _tensor_shape(state, run_name) != [25, 4]:
            raise ValueError(f"unexpected run embedding shape: {run_name}")
        pitch.extend(_tensor_values(state, pitch_name))
        run.extend(_tensor_values(state, run_name))
    embedding_exp = _pow2_exponent(max(max(map(abs, pitch)), max(map(abs, run))))
    records = [
        {"name": "embedding.pitch", "dtype": "i8", "shape": [4, 128, EMBED],
         "values": _quantize_shared(pitch, embedding_exp)},
        {"name": "embedding.run", "dtype": "i8", "shape": [4, 25, 4],
         "values": _quantize_shared(run, embedding_exp)},
    ]
    for layer, input_width in ((0, 80), (1, HIDDEN)):
        for kind, expected_shape in (("ih", [3 * HIDDEN, input_width]),
                                     ("hh", [3 * HIDDEN, HIDDEN])):
            source = f"gru.weight_{kind}_l{layer}"
            if _tensor_shape(state, source) != expected_shape:
                raise ValueError(f"unexpected GRU shape for {source}")
            q, exponents = _quantize_rows(_tensor_values(state, source), expected_shape)
            records.extend((
                {"name": f"gru.l{layer}.weight_{kind}", "dtype": "i8",
                 "shape": expected_shape, "values": q},
                {"name": f"gru.l{layer}.exp_{kind}", "dtype": "i8",
                 "shape": [3 * HIDDEN], "values": exponents},
            ))
        for kind in ("ih", "hh"):
            source = f"gru.bias_{kind}_l{layer}"
            if _tensor_shape(state, source) != [3 * HIDDEN]:
                raise ValueError(f"unexpected GRU bias shape for {source}")
            records.append({"name": f"gru.l{layer}.bias_{kind}", "dtype": "i32be",
                            "shape": [3 * HIDDEN],
                            "values": _bias_q12(_tensor_values(state, source))})
    for head, rows in (("change", 4), ("pitch", 4 * 128)):
        wname = f"{head}.weight"
        bname = f"{head}.bias"
        shape = [rows, HIDDEN]
        if _tensor_shape(state, wname) != shape or _tensor_shape(state, bname) != [rows]:
            raise ValueError(f"unexpected output head shape for {head}")
        q, exponents = _quantize_rows(_tensor_values(state, wname), shape)
        records.extend((
            {"name": f"head.{head}.weight", "dtype": "i8", "shape": shape,
             "values": q},
            {"name": f"head.{head}.exp", "dtype": "i8", "shape": [rows],
             "values": exponents},
            {"name": f"head.{head}.bias", "dtype": "i32be", "shape": [rows],
             "values": _bias_q12(_tensor_values(state, bname))},
        ))
    sigmoid, tanh = _lut_values()
    records.extend((
        {"name": "lut.sigmoid_q15", "dtype": "u16be", "shape": [LUT_LEN],
         "values": sigmoid},
        {"name": "lut.tanh_q15", "dtype": "i16be", "shape": [LUT_LEN],
         "values": tanh},
    ))
    return records, embedding_exp


def _record_bytes(record: dict) -> bytes:
    values = record["values"]
    dtype = record["dtype"]
    if dtype == "i8":
        if any(v < -128 or v > 127 for v in values):
            raise ValueError(f"int8 record out of range: {record['name']}")
        return bytes(v & 0xFF for v in values)
    code = {"u16be": ">H", "i16be": ">h", "i32be": ">i"}.get(dtype)
    if code is None:
        raise ValueError(f"unknown record type: {dtype}")
    return b"".join(struct.pack(code, v) for v in values)


def build_export(state: dict, checkpoint_sha256: str) -> bytes:
    """Build a deterministic T64NCF1 file from an event-GRU64 state dict."""
    if len(checkpoint_sha256) != 64:
        raise ValueError("checkpoint_sha256 must be a hexadecimal SHA-256")
    bytes.fromhex(checkpoint_sha256)
    records, embedding_exp = _records_from_state(state)
    payload_parts = []
    descriptors = []
    offset = 0
    for record in records:
        raw = _record_bytes(record)
        expected = math.prod(record["shape"]) * {"i8": 1, "u16be": 2,
                    "i16be": 2, "i32be": 4}[record["dtype"]]
        if len(raw) != expected:
            raise ValueError(f"record length mismatch: {record['name']}")
        descriptors.append({"name": record["name"], "dtype": record["dtype"],
                            "shape": record["shape"], "offset": offset,
                            "nbytes": len(raw)})
        payload_parts.append(raw)
        offset += len(raw)
    metadata = {
        "schema": SCHEMA,
        "rights_status": "research-only-unverified",
        "source_checkpoint_sha256": checkpoint_sha256,
        "geometry": {"voices": 4, "voice_order": ["P1", "P2", "TR", "NO"],
                     "pitch_vocab": 128, "embedding": {"pitch": 16, "run": 4},
                     "layers": 2, "hidden": HIDDEN},
        "input_order": "for each voice in P1,P2,TR,NO order: pitch embedding (16), run-length embedding (4)",
        "gru_gate_order": ["reset", "update", "new"],
        "gru_bias_order": ["input", "recurrent"],
        "arithmetic": {
            "rounding": "nearest, ties away from zero",
            "weights": "symmetric signed int8, per-output-row power-of-two exponent; real=q*2^exponent",
            "embedding_exponent": embedding_exp,
            "hidden_q": HIDDEN_Q,
            "gate_pre_q": GATE_Q,
            "logit_q": GATE_Q,
            "accumulator": "signed int32 exact dot product; conversion to gate Q12 rounds as specified",
            "saturation": "int8 embeddings clamp to [-127,127]; hidden tanh Q7 clamps to [-128,127]; Q12 accumulator results saturate to signed int32",
            "nonlinearity": "1025-entry Q15 lookup on [-8,+8] with 1/64 spacing and integer linear interpolation from Q12 input; sigmoid is unsigned Q15 [0,32768], tanh converts to signed Q7",
            "gru_equation": "PyTorch reset/update/new: r=sigmoid(x_r+h_r), z=sigmoid(x_z+h_z), n=tanh(x_n+r*h_n), h=(1-z)*n+z*h; each input/recurrent bias is applied on its stated side",
        },
        "records": descriptors,
    }
    header = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return MAGIC + struct.pack(">I", len(header)) + header + b"".join(payload_parts)


def parse_export(data: bytes) -> tuple[dict, bytes]:
    if len(data) < 12 or data[:8] != MAGIC:
        raise ValueError("invalid T64NCF1 magic")
    header_len = struct.unpack_from(">I", data, 8)[0]
    end = 12 + header_len
    if end > len(data):
        raise ValueError("truncated T64NCF1 header")
    header = json.loads(data[12:end])
    if header.get("schema") != SCHEMA:
        raise ValueError("unsupported export schema")
    payload = data[end:]
    names = set()
    expected_offset = 0
    for record in header.get("records", []):
        name = record.get("name")
        if not name or name in names:
            raise ValueError("missing or duplicate tensor record")
        names.add(name)
        start, size = record.get("offset"), record.get("nbytes")
        if not isinstance(start, int) or not isinstance(size, int) or start < 0 or size < 0:
            raise ValueError("invalid tensor record bounds")
        if start != expected_offset:
            raise ValueError("tensor records must be contiguous and ordered")
        if start + size > len(payload):
            raise ValueError(f"truncated tensor record: {name}")
        expected = math.prod(record["shape"]) * {"i8": 1, "u16be": 2,
                    "i16be": 2, "i32be": 4}.get(record["dtype"], 0)
        if size != expected:
            raise ValueError(f"tensor record size mismatch: {name}")
        expected_offset += size
    if not header.get("records"):
        raise ValueError("empty tensor record table")
    if expected_offset != len(payload):
        raise ValueError("unclaimed bytes at end of payload")
    if names != set(RECORD_C_NAMES):
        raise ValueError("required tensor records are missing")
    return header, payload


def _flat_values(payload: bytes, record: dict) -> list[int]:
    start, size = record["offset"], record["nbytes"]
    raw = payload[start:start + size]
    dtype = record["dtype"]
    if dtype == "i8":
        return [v if v < 128 else v - 256 for v in raw]
    fmt = {"u16be": ">H", "i16be": ">h", "i32be": ">i"}[dtype]
    width = struct.calcsize(fmt)
    return [struct.unpack_from(fmt, raw, i)[0] for i in range(0, len(raw), width)]


def _reshape(values: list[int], shape: list[int]):
    if len(shape) == 1:
        return values
    width = math.prod(shape[1:])
    return [_reshape(values[i:i + width], shape[1:])
            for i in range(0, len(values), width)]


def _interp_lut(value_q12: int, values: list[int]) -> int:
    value = max(LUT_MIN_Q12, min(-LUT_MIN_Q12, int(value_q12)))
    offset = value - LUT_MIN_Q12
    index, remainder = divmod(offset, LUT_STEP_Q12)
    if index >= LUT_LEN - 1:
        return values[-1]
    delta = values[index + 1] - values[index]
    return values[index] + round_shift(delta * remainder, -6)


class FixedPointModel:
    """Pure integer event-GRU64 step and sequence evaluator."""

    def __init__(self, data: bytes):
        self.header, self.payload = parse_export(data)
        self.records = {r["name"]: r for r in self.header["records"]}
        self.arrays = {name: _reshape(_flat_values(self.payload, record), record["shape"])
                       for name, record in self.records.items()}
        self.embedding_exp = self.header["arithmetic"]["embedding_exponent"]
        self.sigmoid_lut = self.arrays["lut.sigmoid_q15"]
        self.tanh_lut = self.arrays["lut.tanh_q15"]

    def _project_q12(self, matrix: str, exponents: str,
                     vector: list[int], vector_exp: int) -> list[int]:
        rows = self.arrays[matrix]
        row_exp = self.arrays[exponents]
        if any(len(row) != len(vector) for row in rows):
            raise ValueError(f"projection geometry mismatch for {matrix}")
        result = []
        for weights, exponent in zip(rows, row_exp):
            acc = sum(int(w) * int(x) for w, x in zip(weights, vector))
            q_shift = int(exponent) + vector_exp + GATE_Q
            result.append(sat_i32(round_shift(acc, q_shift)))
        return result

    def _embeddings(self, notes: list[int], runs: list[int]) -> list[int]:
        if len(notes) != 4 or len(runs) != 4:
            raise ValueError("step requires four notes and four run lengths")
        pitch = self.arrays["embedding.pitch"]
        run = self.arrays["embedding.run"]
        features = []
        for voice in range(4):
            note, length = int(notes[voice]), int(runs[voice])
            if not 0 <= note < 128 or not 0 <= length < 25:
                raise ValueError("note/run index out of range")
            features.extend(pitch[voice][note])
            features.extend(run[voice][length])
        return features

    def step(self, notes: list[int], runs: list[int],
             hidden: list[list[int]] | None = None) -> dict:
        if hidden is None:
            hidden = [[0] * HIDDEN for _ in range(2)]
        if len(hidden) != 2 or any(len(layer) != HIDDEN for layer in hidden):
            raise ValueError("expected two 64-byte hidden states")
        if any(v < -128 or v > 127 for layer in hidden for v in layer):
            raise ValueError("hidden state outside signed int8")
        input_vector = self._embeddings(notes, runs)
        next_hidden = []
        for layer in range(2):
            prefix = f"gru.l{layer}."
            input_exp = self.embedding_exp if layer == 0 else -HIDDEN_Q
            input_part = self._project_q12(prefix + "weight_ih", prefix + "exp_ih",
                                           input_vector, input_exp)
            state_part = self._project_q12(prefix + "weight_hh", prefix + "exp_hh",
                                           hidden[layer], -HIDDEN_Q)
            bias_input = self.arrays[prefix + "bias_ih"]
            bias_state = self.arrays[prefix + "bias_hh"]
            output = [0] * HIDDEN
            for unit in range(HIDDEN):
                reset_i = unit
                update_i = HIDDEN + unit
                new_i = 2 * HIDDEN + unit
                reset = _interp_lut(sat_i32(input_part[reset_i] + bias_input[reset_i]
                                           + state_part[reset_i] + bias_state[reset_i]),
                                    self.sigmoid_lut)
                update = _interp_lut(sat_i32(input_part[update_i] + bias_input[update_i]
                                            + state_part[update_i] + bias_state[update_i]),
                                     self.sigmoid_lut)
                candidate_state = state_part[new_i] + bias_state[new_i]
                candidate = input_part[new_i] + bias_input[new_i]
                candidate += round_shift(candidate_state * reset, -SIGMOID_Q)
                tanh_q15 = _interp_lut(sat_i32(candidate), self.tanh_lut)
                new_value = max(-128, min(127, round_shift(tanh_q15, -8)))
                mixed = update * int(hidden[layer][unit]) + ((1 << SIGMOID_Q) - update) * new_value
                output[unit] = max(-128, min(127, round_shift(mixed, -SIGMOID_Q)))
            next_hidden.append(output)
            input_vector = output
        change = self._project_q12("head.change.weight", "head.change.exp",
                                   next_hidden[-1], -HIDDEN_Q)
        change = [sat_i32(v + b) for v, b in zip(change, self.arrays["head.change.bias"])]
        pitch = self._project_q12("head.pitch.weight", "head.pitch.exp",
                                  next_hidden[-1], -HIDDEN_Q)
        pitch = [sat_i32(v + b) for v, b in zip(pitch, self.arrays["head.pitch.bias"])]
        return {"hidden": next_hidden, "change_q12": change,
                "pitch_q12": [pitch[v * 128:(v + 1) * 128] for v in range(4)]}

    def sequence(self, notes: list[list[int]], runs: list[list[int]]) -> list[dict]:
        if len(notes) != len(runs):
            raise ValueError("notes/runs sequence lengths differ")
        hidden = [[0] * HIDDEN for _ in range(2)]
        outputs = []
        for note, run in zip(notes, runs):
            result = self.step(note, run, hidden)
            hidden = result["hidden"]
            outputs.append(result)
        return outputs


def _format_c_values(values: list[int], depth: int = 16) -> str:
    lines = []
    for start in range(0, len(values), depth):
        lines.append("    " + ", ".join(str(v) for v in values[start:start + depth]))
    return ",\n".join(lines)


def _format_nested(values, shape: list[int], flat: list[int]) -> str:
    pos = 0
    def emit(dim: int) -> str:
        nonlocal pos
        if dim == len(shape) - 1:
            row = flat[pos:pos + shape[dim]]
            pos += shape[dim]
            return "{ " + ", ".join(str(v) for v in row) + " }"
        return "{\n" + ",\n".join("    " * (dim + 1) + emit(dim + 1)
                                      for _ in range(shape[dim])) + "\n" + "    " * dim + "}"
    return emit(0)


def export_c_source(data: bytes) -> str:
    header, payload = parse_export(data)
    lines = ['#include "fixedpoint_gru.h"', ""]
    lines.append(f'const char nc_model_checkpoint_sha256[65] = "{header["source_checkpoint_sha256"]}";')
    lines.append(f'const char nc_model_export_sha256[65] = "{hashlib.sha256(data).hexdigest()}";')
    lines.append(f'const int8_t nc_embedding_exponent = {header["arithmetic"]["embedding_exponent"]};')
    for record in header["records"]:
        c_name = RECORD_C_NAMES[record["name"]]
        values = _flat_values(payload, record)
        shape = record["shape"]
        dims = "".join(f"[{n}]" for n in shape)
        c_type = {"i8": "int8_t", "u16be": "uint16_t",
                  "i16be": "int16_t", "i32be": "int32_t"}[record["dtype"]]
        lines.append(f"const {c_type} {c_name}{dims} = " +
                     _format_nested(None, shape, values) + ";")
    return "\n".join(lines) + "\n"


def _load_event_checkpoint(path: Path) -> tuple[dict, dict, str]:
    import torch

    path = Path(path).resolve()
    checkpoint_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or obj.get("schema") != "t64composer-event-gru64-v1":
        raise ValueError("expected a t64composer-event-gru64-v1 checkpoint")
    state = obj.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError("checkpoint has no state_dict")
    return obj, state, checkpoint_sha


def export_checkpoint(checkpoint: Path, output_dir: Path) -> dict:
    output_dir = Path(output_dir).resolve()
    if PRIVATE_ROOT not in output_dir.parents:
        raise ValueError("soundtrack-derived exports must be under /Volumes/NVM/Tensor64-Private")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_obj, state, checkpoint_sha = _load_event_checkpoint(checkpoint)
    binary = build_export(state, checkpoint_sha)
    model_path = output_dir / "model.t64ncf"
    c_path = output_dir / "model_export.c"
    model_path.write_bytes(binary)
    c_path.write_text(export_c_source(binary), encoding="utf-8")
    try:
        import torch
        torch_version = torch.__version__
    except Exception:
        torch_version = "unknown"
    receipt = {
        "schema": "t64-neural-composer-export-receipt-v1",
        "evidence_class": "HOST_CPU_EXPORT",
        "rights": "research-only-unverified; private model export, not for redistribution",
        "source_checkpoint": str(Path(checkpoint).resolve()),
        "source_checkpoint_sha256": checkpoint_sha,
        "checkpoint_training_seed": checkpoint_obj.get("training_seed"),
        "checkpoint_training_steps": checkpoint_obj.get("train_steps"),
        "export_path": str(model_path),
        "export_sha256": hashlib.sha256(binary).hexdigest(),
        "generated_c_path": str(c_path),
        "generated_c_sha256": hashlib.sha256(c_path.read_bytes()).hexdigest(),
        "python": __import__("sys").version.split()[0],
        "torch": str(torch_version),
        "metadata": parse_export(binary)[0],
    }
    (output_dir / "export_receipt.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return receipt


def evaluate_checkpoint(checkpoint: Path, export_path: Path, manifest: Path,
                        *, seed: int = 1997, windows_count: int = 16) -> dict:
    """Compare integer inference with PyTorch on held-out private score windows."""
    import torch
    from . import neural_events, dataset
    from .cohort import _first, _windows

    obj, state, checkpoint_sha = _load_event_checkpoint(checkpoint)
    export_data = Path(export_path).read_bytes()
    fp = FixedPointModel(export_data)
    if fp.header["source_checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("checkpoint hash does not match frozen export")
    root, meta = dataset.open_manifest(manifest)
    if meta.get("rights_status") != "research-only-unverified":
        raise ValueError("this private audit expects the explicit research-only dataset")
    validation = _first(manifest, "valid", 16, 49)
    windows = list(_windows(validation, 48, seed, count=windows_count))
    net = neural_events.build(hidden=64)
    net.load_state_dict(state, strict=True)
    net.eval()
    torch.set_num_threads(1)
    abs_change = []
    abs_pitch = []
    float_nll = 0.0
    fixed_nll = 0.0
    tokens = 0
    exact_change_argmax = 0
    exact_pitch_argmax = 0
    window_bytes = bytearray()
    with torch.no_grad():
        for _, rows in windows:
            in_notes = [list(r) for r in rows[:-1]]
            out_notes = [list(r) for r in rows[1:]]
            run = neural_events.run_features(rows[:-1])
            window_bytes.extend(bytes(v for r in rows for v in r))
            x = torch.tensor([in_notes], dtype=torch.long)
            y = torch.tensor([out_notes], dtype=torch.long)
            runs_tensor = torch.tensor([run], dtype=torch.long)
            float_change, float_pitch = net(x, runs_tensor)
            fixed_rows = fp.sequence(in_notes, [list(v) for v in run])
            fixed_change = torch.tensor([[r["change_q12"] for r in fixed_rows]], dtype=torch.float32) / 4096.0
            fixed_pitch = torch.tensor([[r["pitch_q12"] for r in fixed_rows]], dtype=torch.float32) / 4096.0
            abs_change.extend(abs(a - b) for a, b in zip(
                float_change.reshape(-1).tolist(), fixed_change.reshape(-1).tolist()))
            abs_pitch.extend(abs(a - b) for a, b in zip(
                float_pitch.reshape(-1).tolist(), fixed_pitch.reshape(-1).tolist()))
            float_pitch_score = float_pitch.clone()
            fixed_pitch_score = fixed_pitch.clone()
            float_pitch_score.scatter_(3, x.unsqueeze(-1), -1.0e9)
            fixed_pitch_score.scatter_(3, x.unsqueeze(-1), -1.0e9)
            changed = (x != y)
            float_change_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                float_change, changed.float(), reduction="sum")
            fixed_change_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                fixed_change, changed.float(), reduction="sum")
            float_pitch_loss = torch.nn.functional.cross_entropy(
                float_pitch_score.reshape(-1, 128), y.reshape(-1), reduction="none")
            fixed_pitch_loss = torch.nn.functional.cross_entropy(
                fixed_pitch_score.reshape(-1, 128), y.reshape(-1), reduction="none")
            float_pitch_loss = torch.where(changed.reshape(-1), float_pitch_loss, 0.0)
            fixed_pitch_loss = torch.where(changed.reshape(-1), fixed_pitch_loss, 0.0)
            float_nll += float(float_change_loss + float_pitch_loss.sum())
            fixed_nll += float(fixed_change_loss + fixed_pitch_loss.sum())
            exact_change_argmax += int(((float_change >= 0) == (fixed_change >= 0)).sum())
            exact_pitch_argmax += int((float_pitch_score.argmax(-1) == fixed_pitch_score.argmax(-1)).sum())
            tokens += y.numel()
    abs_change.sort()
    abs_pitch.sort()
    nll_delta = fixed_nll / tokens - float_nll / tokens
    return {
        "schema": "t64-neural-composer-fixedpoint-evaluation-v1",
        "evidence_class": "HOST_CPU_FIXEDPOINT_VS_FLOAT",
        "rights": "research-only-unverified; private derived score windows and model",
        "source_checkpoint_sha256": checkpoint_sha,
        "source_manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "validation_window_sha256": hashlib.sha256(window_bytes).hexdigest(),
        "validation_windows": len(windows),
        "window_frames": 48,
        "seed": seed,
        "tokens": tokens,
        "float_nll_nats": float_nll / tokens,
        "fixedpoint_nll_nats": fixed_nll / tokens,
        "nll_delta_nats": nll_delta,
        "change_logit_mae": sum(abs_change) / max(1, len(abs_change)),
        "change_logit_p99_abs": abs_change[min(len(abs_change)-1, math.ceil(0.99*len(abs_change))-1)],
        "change_logit_max_abs": abs_change[-1],
        "pitch_logit_mae": sum(abs_pitch) / max(1, len(abs_pitch)),
        "pitch_logit_p99_abs": abs_pitch[min(len(abs_pitch)-1, math.ceil(0.99*len(abs_pitch))-1)],
        "pitch_logit_max_abs": abs_pitch[-1],
        "change_decision_agreement": exact_change_argmax / tokens,
        "pitch_argmax_agreement": exact_pitch_argmax / tokens,
        "tolerance": {
            "absolute_nll_delta_nats_max": 0.01,
            "change_logit_max_abs": 0.10,
            "pitch_logit_max_abs": 0.10,
        },
        "within_tolerance": (
            abs(nll_delta) <= 0.01
            and abs_change[-1] <= 0.10 and abs_pitch[-1] <= 0.10),
        "checkpoint_training_seed": obj.get("training_seed"),
        "checkpoint_training_steps": obj.get("train_steps"),
    }


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    receipt = export_checkpoint(args.checkpoint, args.out)
    if args.manifest:
        evaluation = evaluate_checkpoint(args.checkpoint, args.out / "model.t64ncf",
                                         args.manifest)
        receipt["heldout_evaluation"] = evaluation
        (args.out / "heldout_evaluation.json").write_text(
            json.dumps(evaluation, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, sort_keys=True, indent=2))


if __name__ == "__main__":
    _main()
