"""Build and inspect the canonical ONNX vertical slice for Falcon projection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .ids import stable_id
from .manifests import load_json, validate_layout_overlay
from .t64f import (
    decode_quantized_tensor,
    find_tensor,
    pack_sha256,
    read_header,
)


SOURCE_MODEL = "tiiuae/Falcon-H1-Tiny-90M-Instruct"
SOURCE_REVISION = "e6389502a0b12cd8da894b395ba5bf7436873b16"
PROJECTION_TENSOR = "layer.0.gate_proj.weight"
PROJECTION_NODE_NAME = "projection.matmul"
ONNX_OPSET = 18


def projection_ids() -> dict[str, str]:
    model_id = stable_id("model", SOURCE_MODEL)
    revision_id = stable_id(
        "model_revision", model_id, SOURCE_REVISION
    )
    semantic_op_id = stable_id(
        "semantic_op",
        revision_id,
        "layer.0.gate_proj",
        "MatMul",
        [1, 512],
        [1, 768],
    )
    tensor_id = stable_id(
        "tensor", revision_id, PROJECTION_TENSOR, [768, 512]
    )
    return {
        "model_id": model_id,
        "model_revision": revision_id,
        "semantic_op_id": semantic_op_id,
        "tensor_id": tensor_id,
    }


def _initializer(name: str, value: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(value, name=name)


def build_projection_model(pack_path: str | Path) -> onnx.ModelProto:
    pack_path = Path(pack_path)
    header = read_header(pack_path)
    entry = find_tensor(pack_path, PROJECTION_TENSOR)
    if header.group_size != 64:
        raise ValueError(f"unexpected Falcon group size {header.group_size}")
    if (entry.true_rows, entry.cols) != (768, 512):
        raise ValueError(
            f"{PROJECTION_TENSOR}: expected 768x512, got "
            f"{entry.true_rows}x{entry.cols}"
        )

    codes, scales, biases = decode_quantized_tensor(
        pack_path, entry, group_size=header.group_size
    )
    groups = entry.cols // header.group_size
    codes_grouped = codes.reshape(entry.true_rows, groups, header.group_size)
    scales_grouped = scales.reshape(entry.true_rows, groups, 1)
    biases_grouped = biases.reshape(entry.true_rows, groups, 1)

    initializers = [
        _initializer("weight_codes", codes_grouped),
        _initializer("weight_scales", scales_grouped),
        _initializer("weight_biases", biases_grouped),
        _initializer(
            "weight_shape",
            np.asarray([entry.true_rows, entry.cols], dtype=np.int64),
        ),
        _initializer("reduce_axes", np.asarray([1], dtype=np.int64)),
        _initializer("qmax", np.asarray(32767.0, dtype=np.float32)),
        _initializer("qmin", np.asarray(-32767.0, dtype=np.float32)),
        _initializer("zero", np.asarray(0.0, dtype=np.float32)),
        _initializer("one", np.asarray(1.0, dtype=np.float32)),
    ]

    nodes = [
        helper.make_node("Abs", ["x"], ["x_abs"], name="activation.abs"),
        helper.make_node(
            "ReduceMax",
            ["x_abs", "reduce_axes"],
            ["x_max_abs"],
            name="activation.max_abs",
            keepdims=1,
        ),
        helper.make_node(
            "Div", ["x_max_abs", "qmax"], ["x_scale_candidate"],
            name="activation.scale_candidate",
        ),
        helper.make_node(
            "Equal", ["x_max_abs", "zero"], ["x_is_zero"],
            name="activation.is_zero",
        ),
        helper.make_node(
            "Where",
            ["x_is_zero", "one", "x_scale_candidate"],
            ["x_scale"],
            name="activation.scale",
        ),
        helper.make_node(
            "Div", ["x", "x_scale"], ["x_scaled"],
            name="activation.normalize",
        ),
        helper.make_node(
            "Round", ["x_scaled"], ["x_rounded"], name="activation.round_rne"
        ),
        helper.make_node(
            "Clip",
            ["x_rounded", "qmin", "qmax"],
            ["x_clipped"],
            name="activation.clamp",
        ),
        helper.make_node(
            "Cast",
            ["x_clipped"],
            ["x_q_i16"],
            name="activation.cast_i16",
            to=TensorProto.INT16,
        ),
        helper.make_node(
            "Cast",
            ["x_q_i16"],
            ["x_q_f32"],
            name="activation.cast_f32",
            to=TensorProto.FLOAT,
        ),
        helper.make_node(
            "Mul", ["x_q_f32", "x_scale"], ["x_quantized"],
            name="activation.dequantize",
        ),
        helper.make_node(
            "Cast", ["weight_codes"], ["weight_codes_f32"],
            name="weight.cast_codes", to=TensorProto.FLOAT,
        ),
        helper.make_node(
            "Mul", ["weight_codes_f32", "weight_scales"],
            ["weight_scaled_codes"], name="weight.scale_codes",
        ),
        helper.make_node(
            "Add", ["weight_scaled_codes", "weight_biases"],
            ["weight_grouped"], name="weight.add_group_bias",
        ),
        helper.make_node(
            "Reshape", ["weight_grouped", "weight_shape"],
            ["weight_matrix"], name="weight.reshape",
        ),
        helper.make_node(
            "Transpose", ["weight_matrix"], ["weight_transposed"],
            name="weight.transpose", perm=[1, 0],
        ),
        helper.make_node(
            "MatMul", ["x_quantized", "weight_transposed"], ["y"],
            name=PROJECTION_NODE_NAME,
        ),
    ]

    graph = helper.make_graph(
        nodes,
        "Falcon-H1-Tiny-90M layer0 gate projection 768x512",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, entry.cols])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, entry.true_rows])],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="Tensor64",
        producer_version="phase1",
        opset_imports=[helper.make_opsetid("", ONNX_OPSET)],
    )
    model.doc_string = (
        "Canonical semantic workload for one real Falcon-H1-Tiny-90M projection. "
        "Physical T64FHM01 packing is intentionally external."
    )
    ids = projection_ids()
    helper.set_model_props(
        model,
        {
            "tensor64.artifact_kind": "canonical_semantic_workload",
            "tensor64.model_id": ids["model_id"],
            "tensor64.model_revision_id": ids["model_revision"],
            "tensor64.semantic_op_id": ids["semantic_op_id"],
            "tensor64.weight_tensor_id": ids["tensor_id"],
            "tensor64.source_model": SOURCE_MODEL,
            "tensor64.source_revision": SOURCE_REVISION,
            "tensor64.source_weight": PROJECTION_TENSOR,
            "tensor64.weight_quantization":
                "uint4_group_affine_bf16_scale_bias;group_size=64",
            "tensor64.activation_quantization":
                "dynamic_symmetric_int16;scale=max_abs/32767;"
                "round=nearest_even;clamp=[-32767,32767]",
        },
    )
    onnx.checker.check_model(model)
    return model


def write_projection_model(pack_path: str | Path, output_path: str | Path) -> None:
    model = build_projection_model(pack_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(model.SerializeToString(deterministic=True))


def make_layout_overlay(pack_path: str | Path) -> dict[str, Any]:
    pack_path = Path(pack_path)
    header = read_header(pack_path)
    entry = find_tensor(pack_path, PROJECTION_TENSOR)
    ids = projection_ids()
    sha256 = pack_sha256(pack_path)
    layout_id = stable_id(
        "layout",
        ids["tensor_id"],
        sha256,
        entry.index,
        entry.offset,
        entry.byte_length,
        "T64FHM01",
    )
    return {
        "schema_version": 1,
        "model_id": ids["model_id"],
        "model_revision": ids["model_revision"],
        "bindings": [
            {
                "layout_id": layout_id,
                "semantic_op_id": ids["semantic_op_id"],
                "tensor_id": ids["tensor_id"],
                "pack": {
                    "format": "T64FHM01",
                    "artifact": "data/falcon-h1-tiny-90m-g64.t64f",
                    "sha256": sha256,
                },
                "byte_range": {
                    "offset": entry.offset,
                    "length": entry.byte_length,
                },
                "quantization": {
                    "representation": "uint4_group_affine_bf16_scale_bias",
                    "group_size": header.group_size,
                    "metadata": "per-row/per-group BF16 scale then BF16 bias",
                },
                "packing": {
                    "slab_rows": entry.slab_rows,
                    "slab_count": entry.slab_count,
                    "slab_bytes": entry.slab_bytes,
                    "code_bytes_per_slab": entry.code_bytes_per_slab,
                    "order": "group-major;8-row blocks;16 lanes of four nibbles",
                    "alignment_bytes": 16,
                },
            }
        ],
    }


def write_layout_overlay(pack_path: str | Path, output_path: str | Path) -> None:
    overlay = make_layout_overlay(pack_path)
    validate_layout_overlay(overlay)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(overlay, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_layout_schema(
    overlay: dict[str, Any], schema_path: str | Path | None = None
) -> None:
    """Validate both Tensor64 invariants and the published JSON Schema."""
    from .manifests import ManifestError

    validate_layout_overlay(overlay)
    schema_file = Path(schema_path) if schema_path else (
        Path(__file__).resolve().parents[1]
        / "schemas"
        / "layout_overlay.schema.json"
    )
    schema = load_json(schema_file)
    try:
        import jsonschema
    except ImportError as exc:  # pragma: no cover - optional tooling
        raise RuntimeError(
            "ONNX artifact inspection requires jsonschema; install it with "
            "`python3 -m pip install jsonschema`."
        ) from exc
    jsonschema.Draft202012Validator.check_schema(schema)
    errors = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(overlay),
        key=lambda error: list(map(str, error.absolute_path)),
    )
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.absolute_path) or "<root>"
        raise ManifestError(f"layout overlay JSON Schema: {location}: {first.message}")


def _value_shape(value_info: onnx.ValueInfoProto) -> list[int | None]:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return []
    return [
        dim.dim_value if dim.HasField("dim_value") else None
        for dim in tensor_type.shape.dim
    ]


def _inspect_projection(
    model: onnx.ModelProto,
    overlay: dict[str, Any],
    pack_path: str | Path,
    schema_path: str | Path | None = None,
) -> dict[str, Any]:
    """Check ONNX semantics against the separately bound deployed T64F layout."""
    from .manifests import ManifestError

    pack_path = Path(pack_path)
    onnx.checker.check_model(model)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    _validate_layout_schema(overlay, schema_path)

    ids = projection_ids()
    props = {prop.key: prop.value for prop in model.metadata_props}
    expected_props = {
        "tensor64.artifact_kind": "canonical_semantic_workload",
        "tensor64.model_id": ids["model_id"],
        "tensor64.model_revision_id": ids["model_revision"],
        "tensor64.semantic_op_id": ids["semantic_op_id"],
        "tensor64.weight_tensor_id": ids["tensor_id"],
        "tensor64.source_model": SOURCE_MODEL,
        "tensor64.source_revision": SOURCE_REVISION,
        "tensor64.source_weight": PROJECTION_TENSOR,
        "tensor64.weight_quantization":
            "uint4_group_affine_bf16_scale_bias;group_size=64",
        "tensor64.activation_quantization":
            "dynamic_symmetric_int16;scale=max_abs/32767;"
            "round=nearest_even;clamp=[-32767,32767]",
    }
    for key, value in expected_props.items():
        if props.get(key) != value:
            raise ManifestError(
                f"ONNX metadata {key!r}: expected {value!r}, got {props.get(key)!r}"
            )

    if overlay["model_id"] != ids["model_id"]:
        raise ManifestError("layout overlay model_id does not match ONNX workload")
    if overlay["model_revision"] != ids["model_revision"]:
        raise ManifestError("layout overlay model_revision does not match ONNX workload")
    if len(overlay["bindings"]) != 1:
        raise ManifestError("projection overlay must contain exactly one binding")
    binding = overlay["bindings"][0]
    if binding["semantic_op_id"] != ids["semantic_op_id"]:
        raise ManifestError("layout binding semantic_op_id does not match ONNX")
    if binding["tensor_id"] != ids["tensor_id"]:
        raise ManifestError("layout binding tensor_id does not match ONNX")

    entry = find_tensor(pack_path, PROJECTION_TENSOR)
    header = read_header(pack_path)
    if pack_sha256(pack_path) != binding["pack"]["sha256"]:
        raise ManifestError("layout pack SHA-256 does not match deployed T64F pack")
    if binding["pack"].get("format") != "T64FHM01":
        raise ManifestError("layout binding does not identify T64FHM01")
    if binding["byte_range"] != {
        "offset": entry.offset,
        "length": entry.byte_length,
    }:
        raise ManifestError("layout byte range does not match the T64F directory")
    expected_packing = {
        "slab_rows": entry.slab_rows,
        "slab_count": entry.slab_count,
        "slab_bytes": entry.slab_bytes,
        "code_bytes_per_slab": entry.code_bytes_per_slab,
        "order": "group-major;8-row blocks;16 lanes of four nibbles",
        "alignment_bytes": 16,
    }
    if binding["packing"] != expected_packing:
        raise ManifestError("layout packing metadata does not match T64F directory")
    expected_quantization = {
        "representation": "uint4_group_affine_bf16_scale_bias",
        "group_size": header.group_size,
        "metadata": "per-row/per-group BF16 scale then BF16 bias",
    }
    if binding["quantization"] != expected_quantization:
        raise ManifestError("layout quantization metadata does not match T64F pack")

    initializers = {item.name: item for item in model.graph.initializer}
    required_initializers = {
        "weight_codes", "weight_scales", "weight_biases", "weight_shape"
    }
    missing = sorted(required_initializers - set(initializers))
    if missing:
        raise ManifestError(f"ONNX semantic graph is missing initializers: {missing}")
    codes = numpy_helper.to_array(initializers["weight_codes"])
    scales = numpy_helper.to_array(initializers["weight_scales"])
    biases = numpy_helper.to_array(initializers["weight_biases"])
    weight_shape = numpy_helper.to_array(initializers["weight_shape"]).tolist()
    groups = entry.cols // header.group_size
    if codes.dtype != np.uint8 or codes.shape != (
        entry.true_rows, groups, header.group_size
    ):
        raise ManifestError(
            f"ONNX weight_codes has unexpected dtype/shape: {codes.dtype} {codes.shape}"
        )
    expected_group_shape = (entry.true_rows, groups, 1)
    if scales.dtype != np.float32 or scales.shape != expected_group_shape:
        raise ManifestError(
            f"ONNX weight_scales has unexpected dtype/shape: "
            f"{scales.dtype} {scales.shape}"
        )
    if biases.dtype != np.float32 or biases.shape != expected_group_shape:
        raise ManifestError(
            f"ONNX weight_biases has unexpected dtype/shape: "
            f"{biases.dtype} {biases.shape}"
        )
    if weight_shape != [entry.true_rows, entry.cols]:
        raise ManifestError(f"ONNX logical weight shape is unexpected: {weight_shape}")
    expected_codes, expected_scales, expected_biases = decode_quantized_tensor(
        pack_path, entry, group_size=header.group_size
    )
    if not np.array_equal(codes, expected_codes.reshape(codes.shape)):
        raise ManifestError("ONNX logical weight codes do not match the T64F pack")
    if not np.array_equal(scales, expected_scales.reshape(scales.shape)):
        raise ManifestError("ONNX logical weight scales do not match the T64F pack")
    if not np.array_equal(biases, expected_biases.reshape(biases.shape)):
        raise ManifestError("ONNX logical weight biases do not match the T64F pack")

    matmuls = [node for node in model.graph.node if node.op_type == "MatMul"]
    if len(matmuls) != 1 or matmuls[0].name != PROJECTION_NODE_NAME:
        raise ManifestError("ONNX graph must contain exactly the named projection MatMul")
    inputs = {item.name: item for item in inferred.graph.input}
    outputs = {item.name: item for item in inferred.graph.output}
    if "x" not in inputs or _value_shape(inputs["x"]) != [1, entry.cols]:
        raise ManifestError("ONNX projection input shape does not match the real tensor")
    if "y" not in outputs or _value_shape(outputs["y"]) != [1, entry.true_rows]:
        raise ManifestError("ONNX projection output shape does not match the real tensor")

    if entry.code_bytes_total + entry.metadata_bytes_total != entry.byte_length:
        raise ManifestError("T64F byte accounting is internally inconsistent")
    return {
        "artifact_kind": "canonical_semantic_workload",
        "model_id": ids["model_id"],
        "model_revision_id": ids["model_revision"],
        "semantic_op_id": ids["semantic_op_id"],
        "tensor_id": ids["tensor_id"],
        "layout_id": binding["layout_id"],
        "operator": "MatMul",
        "input_shape": [1, entry.cols],
        "weight_shape": [entry.true_rows, entry.cols],
        "output_shape": [1, entry.true_rows],
        "weight_quantization": props["tensor64.weight_quantization"],
        "activation_quantization": props["tensor64.activation_quantization"],
        "logical_weight_elements": entry.true_rows * entry.cols,
        "deployed_pack_format": binding["pack"]["format"],
        "deployed_pack_sha256": binding["pack"]["sha256"],
        "deployed_byte_offset": entry.offset,
        "deployed_parameter_bytes": entry.byte_length,
        "deployed_code_bytes": entry.code_bytes_total,
        "deployed_metadata_bytes": entry.metadata_bytes_total,
        "schema_validated": True,
    }


def inspect_projection_artifacts(
    model_path: str | Path,
    overlay_path: str | Path,
    pack_path: str | Path,
    *,
    schema_path: str | Path | None = None,
) -> dict[str, Any]:
    model = onnx.load_model(str(model_path), load_external_data=True)
    overlay = load_json(overlay_path)
    return _inspect_projection(model, overlay, pack_path, schema_path)


def round_trip_validate_projection(pack_path: str | Path) -> dict[str, Any]:
    """Build and serialize the vertical slice, then validate both round trips."""
    model_bytes = build_projection_model(pack_path).SerializeToString(
        deterministic=True
    )
    model = onnx.load_model_from_string(model_bytes)
    if model.SerializeToString(deterministic=True) != model_bytes:
        raise ValueError("ONNX protobuf did not survive deterministic round trip")

    overlay = make_layout_overlay(pack_path)
    overlay_bytes = json.dumps(overlay, sort_keys=True, separators=(",", ":"))
    decoded_overlay = json.loads(overlay_bytes)
    if decoded_overlay != overlay:
        raise ValueError("layout overlay did not survive JSON round trip")
    return _inspect_projection(model, decoded_overlay, pack_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect = subparsers.add_parser("inspect", help="inspect ONNX and T64F binding")
    inspect.add_argument("--model", required=True)
    inspect.add_argument("--layout", required=True)
    inspect.add_argument("--pack", required=True)
    validate = subparsers.add_parser(
        "validate", help="build the real projection and round-trip validate it"
    )
    validate.add_argument("--pack", required=True)
    args = parser.parse_args(argv)
    if args.command == "inspect":
        result = inspect_projection_artifacts(args.model, args.layout, args.pack)
    else:
        result = round_trip_validate_projection(args.pack)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
