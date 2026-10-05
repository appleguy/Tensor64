from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

try:
    import onnx  # noqa: F401
    from onnx import numpy_helper
    from tensor64_codesign.onnx_projection import (
        inspect_projection_artifacts,
        round_trip_validate_projection,
        write_layout_overlay,
        write_projection_model,
    )
except ImportError as exc:  # pragma: no cover - optional Phase-1 dependencies
    onnx = None
    _OPTIONAL_IMPORT_ERROR = str(exc)
else:
    _OPTIONAL_IMPORT_ERROR = ""


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"


@unittest.skipIf(
    onnx is None,
    f"optional ONNX dependencies unavailable: {_OPTIONAL_IMPORT_ERROR}",
)
class ProjectionArtifactTests(unittest.TestCase):
    def test_real_projection_round_trip_and_exact_layout_accounting(self):
        result = round_trip_validate_projection(PACK)
        self.assertEqual(result["input_shape"], [1, 512])
        self.assertEqual(result["weight_shape"], [768, 512])
        self.assertEqual(result["output_shape"], [1, 768])
        self.assertEqual(result["deployed_parameter_bytes"], 221184)
        self.assertEqual(result["deployed_code_bytes"], 196608)
        self.assertEqual(result["deployed_metadata_bytes"], 24576)
        self.assertTrue(result["schema_validated"])

    def test_inspector_rejects_layout_that_does_not_bind_the_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "projection.onnx"
            overlay_path = Path(directory) / "layout.json"
            write_projection_model(PACK, model_path)
            write_layout_overlay(PACK, overlay_path)
            overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
            overlay["bindings"][0]["byte_range"]["length"] -= 1
            overlay_path.write_text(json.dumps(overlay), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "byte range length"):
                inspect_projection_artifacts(model_path, overlay_path, PACK)

    def test_inspector_rejects_different_deployed_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "projection.onnx"
            overlay_path = Path(directory) / "layout.json"
            write_projection_model(PACK, model_path)
            write_layout_overlay(PACK, overlay_path)
            changed_pack = Path(directory) / "different.t64f"
            changed_pack.write_bytes(PACK.read_bytes() + b"x")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                inspect_projection_artifacts(model_path, overlay_path, changed_pack)

    def test_inspector_rejects_onnx_weights_that_do_not_match_packed_data(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "projection.onnx"
            overlay_path = Path(directory) / "layout.json"
            write_projection_model(PACK, model_path)
            write_layout_overlay(PACK, overlay_path)
            model = onnx.load_model(str(model_path))
            codes_index = next(
                index for index, item in enumerate(model.graph.initializer)
                if item.name == "weight_codes"
            )
            codes = numpy_helper.to_array(
                model.graph.initializer[codes_index]
            ).copy()
            codes[0, 0, 0] = (int(codes[0, 0, 0]) + 1) % 16
            model.graph.initializer[codes_index].CopyFrom(
                numpy_helper.from_array(codes, name="weight_codes")
            )
            onnx.save_model(model, str(model_path))
            with self.assertRaisesRegex(ValueError, "codes do not match"):
                inspect_projection_artifacts(model_path, overlay_path, PACK)


if __name__ == "__main__":
    unittest.main()
