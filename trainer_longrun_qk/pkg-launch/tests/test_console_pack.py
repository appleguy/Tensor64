"""Small CPU fixtures for the saved-model contract and console calibration mix."""

import json
import os
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from console_pack.calibrate import load_rows
from console_pack.mix import mix_archives
from console_pack.model_config import model_config

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]


def checkpoint():
    def tensor(*shape):
        return torch.empty(shape, device="meta")

    return {
        "model": {
            "core.0.gate": tensor(32, 128, 512),
            "core.0.up_shared": tensor(64, 512),
            "core.0.shared.gate.weight": tensor(192, 512),
            "dense.0.attention.q.weight": tensor(512, 512),
            "dense.0.attention.k.weight": tensor(256, 512),
            "dense.0.attention.q_norm": tensor(64),
            "attention_gain": tensor(18),
            "embedding.weight": tensor(2048, 512),
            "engram.rows.weight": tensor((1 << 22) + 3 * (1 << 16) + 4 * (1 << 15), 64),
        },
        "env": {
            "T64_EXPERT_GAIN": "5.657",
            "T64_ENGRAM_O3_BITS": "16",
            "T64_ENGRAM_O4_BITS": "15",
            "T64_CONTEXT": "512",
        },
        "topk": 16,
        "progress": [0, 1, 2, 3],
    }


class ModelConfigTest(unittest.TestCase):
    def test_geometry_and_trained_gate(self):
        state = checkpoint()
        state["model"]["dense.0.attention.gate_weight"] = torch.empty(
            (8, 512), device="meta"
        )
        state["env"].update(T64_ATTN_GATE="head", T64_ATTN_GATE_START="graft")
        meta = model_config(state, {"env": {"T64_TOPK": "16"}})
        self.assertEqual(meta["moe"], [32, 128, 16])
        self.assertEqual(meta["expert_form"], ["hybrid", 5.657, 64])
        self.assertEqual(meta["env"]["T64_ATTN_GATE"], "head")
        self.assertEqual(meta["env"]["T64_ATTN_GATE_START"], "graft")
        self.assertEqual(meta["env"]["T64_ENGRAM_WIDTH"], "64")
        self.assertEqual(meta["env"]["T64_ENGRAM_O3_BITS"], "16")
        self.assertEqual(meta["env"]["T64_ENGRAM_O4_BITS"], "15")
        self.assertEqual(meta["env"]["T64_CONTEXT"], "128")
        self.assertEqual(meta["ctx"], 128)

    def test_legacy_resolved_arm(self):
        state = checkpoint()
        arm = {"env": state.pop("env"), "execution": {"gqa": False}}
        meta = model_config(state, arm)
        self.assertNotIn("T64_ATTN_GATE", meta["env"])
        self.assertEqual(meta["env"]["T64_QK_NORM"], "1")
        self.assertFalse(meta["gqa"])

    def test_mismatches_are_rejected(self):
        state = checkpoint()
        with self.assertRaisesRegex(ValueError, "T64_TOPK"):
            model_config(state, {"env": {"T64_TOPK": "8"}})
        with self.assertRaisesRegex(ValueError, "T64_ATTN_GATE"):
            model_config(state, {"env": {"T64_ATTN_GATE": "head"}})
        with self.assertRaisesRegex(ValueError, "T64_ENGRAM_O4_BITS"):
            model_config(state, {"env": {"T64_ENGRAM_O4_BITS": "18"}})


class CalibrationRowsTest(unittest.TestCase):
    def test_saved_rows_can_include_an_extra_channel(self):
        fields = np.arange(2 * 4 * 128, dtype=np.uint16).reshape(2, 4, 128)
        extra = np.full((2, 1, 128), 65535, dtype=np.uint16)
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp) / "rows.npy"
            for rows in (fields, np.concatenate((fields, extra), axis=1)):
                np.save(path, rows)
                np.testing.assert_array_equal(load_rows(path, 128), fields)
            np.save(path, fields[:, :3])
            with self.assertRaisesRegex(
                ValueError, "token, label, segment and position"
            ):
                load_rows(path, 128)


class MixTest(unittest.TestCase):
    def test_selective_and_full_produce_identical_archives(self):
        web = {
            "module_keys": ["core.0.attention.q.weight", "dense.0.ffn.gate.weight"],
            "up_shared_keys": ["core.0.up_shared"],
            "embed_freq": [1, 0],
            "meta_json": np.array([1], dtype=np.uint8),
            "cnt_mod": [4, 8],
            "cnt_final": [4],
            "cnt_exp_gate": [[4, 0]],
            "cnt_exp_up": [[4, 0]],
            "cnt_exp_down": [[4, 0]],
            "cnt_up_shared": [4],
        }
        moments = (
            "H_mod_0",
            "H_mod_1",
            "H_final",
            "H_exp_gate",
            "H_exp_up",
            "H_exp_down",
            "H_up_shared",
        )
        web.update(
            {key: np.full((2, 2), i, dtype=np.float32) for i, key in enumerate(moments)}
        )
        qa = dict(web, cnt_mod=[2, 1], cnt_exp_down=[[0, 2]])
        qa.update({key: web[key] + 10 for key in moments})
        from_qa = {"H_mod_0", "H_exp_down"}
        selected_web = {key: val for key, val in web.items() if key not in from_qa}
        selected_qa = {key: qa[key] for key in ("module_keys", *from_qa)}
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            np.savez(root / "web.npz", **web)
            np.savez(root / "qa.npz", **qa)
            np.savez(root / "selected_web.npz", **selected_web, mix_side="web")
            np.savez(root / "selected_qa.npz", **selected_qa, mix_side="qa")
            full = root / "full.npz"
            selective = root / "selective.npz"
            mix_archives(root / "web.npz", root / "qa.npz", full)
            mix_archives(root / "selected_web.npz", root / "selected_qa.npz", selective)
            self.assertEqual(full.read_bytes(), selective.read_bytes())
            with np.load(selective) as result:
                for key in moments:
                    np.testing.assert_array_equal(
                        result[key], (qa if key in from_qa else web)[key]
                    )
                np.testing.assert_array_equal(result["cnt_mod"], web["cnt_mod"])
                np.testing.assert_array_equal(
                    result["cnt_exp_down"], web["cnt_exp_down"]
                )
            with self.assertRaisesRegex(ValueError, "selective web and QA"):
                mix_archives(
                    root / "selected_qa.npz", root / "selected_web.npz", selective
                )


class QuantizeTest(unittest.TestCase):
    def test_console_context_at_export(self):
        with patch.object(sys, "path", [str(REPO), *sys.path]):
            from trainer_core.l1 import export_n1

        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            model, pack, out = (Path(tmp) / name for name in ("model.pt", "pack.bin", "model.npz"))
            weights = {key: torch.ones(1, 8) for key in (*export_n1.W8, *export_n1.F32)}
            weights["engram.rows.weight"] = torch.zeros(8 + 3 * 4 + 4 * 1024, 1)
            torch.save({"model": weights, "env": {"T64_CONTEXT": "512"}}, model)
            source = {"checkpoint_sha256": export_n1.sha256(model)}
            argv = ["export_n1", str(model), str(pack), str(out)]
            with patch.object(sys, "argv", argv), patch.object(export_n1, "BANKS", (8,)):
                for config in ({}, {"context": 64}, {"context": 256}, {"context": 512}):
                    export_n1.export.PackWriter(config, source).write(pack)
                    with self.subTest(config=config), self.assertRaisesRegex(SystemExit, "128 total tokens"):
                        export_n1.main()
                    self.assertFalse(out.exists())
                export_n1.export.PackWriter({"context": 128, "engram_o4_bits": 10}, source).write(pack)
                export_n1.main()
            with np.load(out) as weights:
                self.assertEqual(json.loads(weights["meta"].item())["config"]["context"], 128)
            self.assertEqual(json.loads(out.with_suffix(".npz.json").read_text())["config"]["context"], 128)

    def test_pack_payload_and_header_are_repeatable(self):
        def unpack(path):
            raw = path.read_bytes()
            self.assertEqual(raw[:8], b"T64L1P1\0")
            end = 12 + struct.unpack(">I", raw[8:12])[0]
            return json.loads(raw[12:end]), raw[end:]

        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            weights = rng.normal(0, 0.02, (64, 8)).astype(np.float32)
            key = "dense.0.attention.q.weight"
            np.savez(root / "weights.npz", keys=[key], W_0=weights)
            identity = np.eye(8, dtype=np.float32)
            np.savez(
                root / "calib.npz",
                module_keys=[key],
                H_mod_0=identity,
                H_final=identity,
                H_exp_gate=[],
                H_exp_up=[],
                H_exp_down=[],
                H_up_shared=[],
                up_shared_keys=[],
            )
            run_meta = model_config(checkpoint(), {})
            for number in (1, 2):
                output = root / f"run {number}"
                output.mkdir()
                meta = output / "run-meta.json"
                meta.write_text(json.dumps(run_meta), encoding="utf-8")
                subprocess.run(
                    [
                        sys.executable,
                        "-P",
                        "-B",
                        "-m",
                        "console_pack.quantize",
                        "--tree",
                        str(REPO),
                        "--weights",
                        str(root / "weights.npz"),
                        "--calib",
                        str(root / "calib.npz"),
                        "--run-meta",
                        str(meta),
                        "--out-pack",
                        str(output / "model.t64pack"),
                        "--out-meta",
                        str(output / "quant.json"),
                        "--workers",
                        str(number),
                    ],
                    env=dict(os.environ, PYTHONPATH=str(PACKAGE)),
                    check=True,
                    capture_output=True,
                    text=True,
                )
            one_header, one_payload = unpack(root / "run 1/model.t64pack")
            two_header, two_payload = unpack(root / "run 2/model.t64pack")
            self.assertEqual(one_payload, two_payload)
            for number, header in enumerate((one_header, two_header), 1):
                self.assertEqual(header["config"]["context"], 128)
                self.assertEqual(
                    header["source"].pop("run_meta"),
                    str(root / f"run {number}/run-meta.json"),
                )
                self.assertEqual(header["config"]["engram_o4_bits"], 15)
            self.assertEqual(one_header, two_header)
