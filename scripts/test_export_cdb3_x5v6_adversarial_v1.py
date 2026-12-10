#!/usr/bin/env python3
"""Independent CPU-only CDB3 review tests (SCO-588; HOST / UNCLEAN).

Run with the repository root on sys.path, or execute this file directly.
No checkpoint, corpus, lockbox, GPU, console, or network is used. Fixture
geometry and byte decoding are specified here, not imported from B01's tests.
Known defects remain ordinary failing tests and are listed in B01-review.md.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t64_quality.engram_v2 import engram_v2_indices
from experiments.t64_quality.t64cs_hybrid import T64CSHybrid
from scripts import export_cdb3_x5v6_v1 as ex
from scripts import x5v6_moe as moe

SCRATCH = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")


def matrix_element(codes, scales, rows, row, col):
    """Decode the documented BE word/nibble ABI without the exporter unpacker."""
    tile = (col // 64) * (rows // 8) + row // 8
    word_index = tile * 128 + ((col % 64) // 4) * 8 + row % 8
    word = struct.unpack_from(">H", codes, 2 * word_index)[0]
    q = ((word >> (4 * (col % 4))) & 15) - 8
    scale = struct.unpack_from(">h", scales, 2 * tile)[0]
    return q, scale


def table_row(blob, row, bits):
    """Independent sector/row decoder for all three deployed row encodings."""
    size = 64 * bits // 8 + (2 if bits < 16 else 0)
    offset = (row // (512 // size)) * 512 + row % (512 // size) * size
    if bits == 16:
        return torch.tensor(struct.unpack_from(">64e", blob, offset))
    scale = struct.unpack_from(">e", blob, offset + size - 2)[0]
    if bits == 8:
        codes = struct.unpack_from(">64b", blob, offset)
    else:
        codes = [n - 8 for b in blob[offset:offset + 32] for n in (b >> 4, b & 15)]
    return torch.tensor(codes) * scale


def fixture_state():
    """Full ten-expert CDB3 state; zero views keep the CPU fixture inexpensive."""
    zero = torch.tensor(0.0)
    state = {
        "embedding.weight": zero.expand(8192, 512),
        "step_embed.weight": torch.arange(20.0)[:, None].expand(20, 512),
        "final_norm.weight": torch.ones(512),
        "lookahead.default_h": zero.expand(512),
        "lookahead.early_norm.weight": torch.ones(512),
        "engram.h_norm.weight": torch.ones(512),
        "engram.k_norm.weight": torch.ones(512),
        "engram.k_proj.weight": zero.expand(512, 512),
        "engram.v_proj.weight": zero.expand(512, 512),
    }
    # Distinct experts and asymmetric coordinates catch expert, gate/up and
    # transpose swaps. All nonzero tile maxima have exactly representable Q15.
    gu = torch.zeros(10, 512, 1280)
    down = torch.zeros(10, 640, 512)
    for e in range(10):
        s = (e + 1) / 32768
        gu[e, 7, 63] = 7 * s
        gu[e, 65, 639] = -7 * s
        gu[e, 9, 640 + 127] = 7 * s
        gu[e, 511, 1279] = -7 * s
        down[e, 63, 7] = 7 * s
        down[e, 639, 511] = -7 * s
    projs = (("attn.q_proj", (512, 512)), ("attn.k_proj", (128, 512)),
             ("attn.v_proj", (128, 512)), ("attn.o_proj", (512, 512)),
             ("shared_ffn.gate_proj", (704, 512)),
             ("shared_ffn.up_proj", (704, 512)),
             ("shared_ffn.down_proj", (512, 704)))
    for layer in range(10):
        p = f"blocks.{layer}."
        for name, shape in projs:
            state[p + name + ".weight"] = zero.expand(shape)
        if layer in (0, 9):
            gate = torch.zeros(704, 512)
            gate[703, 511] = 7 * 13 / 32768
            state[p + "shared_ffn.gate_proj.weight"] = gate
            down_shared = torch.zeros(512, 704)
            down_shared[511, 703] = -7 * 17 / 32768
            state[p + "shared_ffn.down_proj.weight"] = down_shared
        state[p + "attn_norm.weight"] = torch.ones(512)
        state[p + "ffn_norm.weight"] = torch.ones(512)
        state[p + "experts.w_gate_up"] = gu
        state[p + "experts.w_down"] = down
        state[f"routers.{layer}.weight"] = zero.expand(10, 512)
    # Exercise both non-multiple-of-sector prime tails, all orders and heads.
    for i in range(8):
        rows = 17 if i < 4 else 29
        values = (torch.arange(rows * 64).reshape(rows, 64) % 127 - 63).float()
        state[f"engram.tables.{i}"] = values * ((i + 1) / 1024)
    return state


class NumericalAdversarialTests(unittest.TestCase):
    def test_all_lanes_nibbles_tiles_and_signed_scales(self):
        a = torch.empty(16, 128)
        for rt in range(2):
            for ct in range(2):
                q = (torch.arange(512).reshape(8, 64) % 15 - 7).float()
                a[rt * 8:(rt + 1) * 8, ct * 64:(ct + 1) * 64] = q * ((1 + rt + 2 * ct) / 32768)
        codes, scales, _ = ex.quantize_matrix(a)
        for row in range(16):
            for col in range(128):
                q, scale = matrix_element(codes, scales, 16, row, col)
                self.assertEqual(scale, 1 + row // 8 + 2 * (col // 64))
                self.assertEqual(q * scale / 32768, a[row, col].item())

    def test_q15_extremes_underflow_and_nonfinite(self):
        for magnitude in (0.0, 1e-40, 1e-12, 7 / 32768, 7 * 32767 / 32768):
            with self.subTest(magnitude=magnitude):
                w = torch.full((8, 64), magnitude)
                codes, scales, metrics = ex.quantize_matrix(w)
                q, scale = matrix_element(codes, scales, 8, 0, 0)
                self.assertTrue(1 <= scale <= 32767)
                self.assertLessEqual(abs(q * scale / 32768 - magnitude), metrics["max_error_bound"] + 1e-7)
        for magnitude in (7.0, 1e20, -1e20, float("inf"), float("nan")):
            with self.subTest(rejected=magnitude), self.assertRaises(ValueError):
                ex.quantize_matrix(torch.full((8, 64), magnitude))

    def test_engram_independent_sector_decode_and_extremes(self):
        for bits in (4, 8, 16):
            for rows in (2, 17, 29):
                with self.subTest(bits=bits, rows=rows):
                    w = (torch.arange(rows * 64).reshape(rows, 64) % 31 - 15).float() / 32
                    blob, metrics = ex.pack_table(w, bits)
                    size = 64 * bits // 8 + (2 if bits < 16 else 0)
                    self.assertEqual(len(blob), math.ceil(rows / (512 // size)) * 512)
                    for row in range(rows):
                        self.assertLessEqual((table_row(blob, row, bits) - w[row]).abs().max().item(),
                                             metrics["max_error_bound"] + 1e-7)
            for magnitude in (0.0, 1e-40, 1e-9):
                blob, _ = ex.pack_table(torch.full((17, 64), magnitude), bits)
                self.assertTrue(torch.isfinite(table_row(blob, 16, bits)).all())
            with self.subTest(overflow=bits), self.assertRaises(ValueError):
                ex.pack_table(torch.full((17, 64), 1e20), bits)

    def test_nondefault_expert_counts_rejected_before_writing(self):
        for count in (0, 1, 3, 8, 14, 32):
            with self.subTest(count=count), tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
                out = Path(tmp) / "export"
                cfg = replace(ex.cdb3_config(), num_experts=count)
                with self.assertRaisesRegex(ValueError, "num_experts"):
                    ex.export_state_dict({}, cfg, out)
                self.assertFalse(out.exists())

    def test_moe_packer_nondefault_counts_and_fixed_stride(self):
        # Generic packer supports other counts; CDB3 intentionally supports ten.
        shared = bytearray(192)
        shared[:16] = b"T64X5G02" + struct.pack(">II", 2, 0)
        struct.pack_into(">IIII", shared, 16, 64, 64, 128, 64)
        width = 64
        for count in (1, 3, 8, 14, 32):
            bank = []
            for local in range(2):
                experts = []
                for expert in range(count):
                    marker = local * 32 + expert
                    mats = {f"{n}.{p}": bytes([marker]) * size
                            for n in ("wg", "wu", "wd")
                            for p, size in (("codes", 16384), ("scales", 128))}
                    experts.append(mats)
                bank.append(experts)
            blob = moe.make_group(bytes(shared), bank, count, width)
            self.assertEqual(struct.unpack_from(">II", blob, 8), (2, count))
            for local in range(2):
                off, n, eo, en = struct.unpack_from(">IIII", blob, 16 + local * 16)
                self.assertEqual((off | n | eo | en) & 63, 0)
                self.assertEqual(en, 3 * (16384 + 128))
                for expert in range(count):
                    self.assertEqual(blob[eo + expert * en], local * 32 + expert)


class ExportAdversarialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="sco588-cdb3-", dir=SCRATCH)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = Path(cls.tmp.name) / "export"
        cls.cfg = ex.cdb3_config(rows=(17, 29), max_seq_len=4)
        cls.state = fixture_state()
        cls.manifest = ex.export_state_dict(cls.state, cls.cfg, cls.out)

    @contextmanager
    def altered_manifest(self):
        path = self.out / "manifest.json"
        original = path.read_bytes()
        manifest = copy.deepcopy(self.manifest)
        try:
            yield manifest
        finally:
            path.write_bytes(original)

    def save_manifest(self, manifest):
        (self.out / "manifest.json").write_text(json.dumps(manifest) + "\n")

    def test_full_expert_split_transpose_and_alignment(self):
        for layer in (0, 9):
            blob = (self.out / f"x5_g{layer // 2}.bin").read_bytes()
            local = layer % 2
            shared, shared_size, expert_off, stride = struct.unpack_from(">IIII", blob, 16 + 16 * local)
            self.assertEqual(expert_off, shared + shared_size)
            self.assertEqual(stride, 3 * (640 * 512 // 2 + 640 * 512 // 256))
            for expert in range(10):
                start = expert_off + expert * stride
                for part, coordinates in (("wg", ((63, 7, 7), (639, 65, -7))),
                                          ("wu", ((127, 9, 7), (639, 511, -7))),
                                          ("wd", ((7, 63, 7), (511, 639, -7)))):
                    d = self.manifest["records"][f"L{layer}.E{expert}.{part}"]
                    index = ("wg", "wu", "wd").index(part)
                    self.assertEqual(d["codes_offset"], start + index * (163840 + 1280))
                    self.assertEqual(d["scales_offset"], d["codes_offset"] + 163840)
                    codes = blob[d["codes_offset"]:d["codes_offset"] + d["codes_bytes"]]
                    scales = blob[d["scales_offset"]:d["scales_offset"] + d["scales_bytes"]]
                    for row, col, expected_q in coordinates:
                        q, scale = matrix_element(codes, scales, d["shape"][0], row, col)
                        self.assertEqual((q, scale), (expected_q, expert + 1))
        for d in self.manifest["records"].values():
            for key in ("offset", "codes_offset", "scales_offset"):
                if key in d:
                    self.assertEqual(d[key] % (512 if d["kind"] == "engram_rows" else 64), 0)

    def test_engram_order_head_prime_tail_and_history(self):
        blob = (self.out / "engram_tables.bin").read_bytes()
        decoder = ex.HostDecoder.__new__(ex.HostDecoder)
        decoder.cfg, decoder.manifest, decoder.w = self.cfg, self.manifest, {}
        for i in range(8):
            name = f"engram.tables.{i}"
            d = self.manifest["records"][name]
            self.assertEqual((d["order"], d["head"], d["shape"]),
                             (2 + i // 4, i % 4, [17 if i < 4 else 29, 64]))
            data = blob[d["offset"]:d["offset"] + d["bytes"]]
            rows = torch.stack([table_row(data, row, 8) for row in range(d["shape"][0])])
            self.assertLessEqual((rows - self.state[name]).abs().max().item(), d["max_error_bound"] + 1e-7)
            decoder.w[name] = rows
        tokens = torch.tensor([[0, 8191, 17, 3]])
        for left in (None, torch.tensor([[5]]), torch.tensor([[2, 7]])):
            indices = engram_v2_indices(tokens, (2, 3), 4, (17, 29), 8192, left_ctx=left)
            decoder.history = [] if left is None else left[0].tolist()
            for pos, token in enumerate(tokens[0].tolist()):
                expected = torch.cat([decoder.w[f"engram.tables.{o * 4 + h}"][indices[o][h][0, pos]]
                                      for o in range(2) for h in range(4)])
                self.assertTrue(torch.equal(decoder.memory(token), expected))
                decoder.history = (decoder.history + [token])[-2:]

    def test_c2k_vocab_and_engram_document_boundary(self):
        cfg = replace(self.cfg, vocab_size=2048)
        self.assertEqual(ex.record_specs(cfg)["emb"]["shape"], [2048, 512])
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            ex.validate_config(replace(cfg, vocab_size=4096))
        decoder = ex.HostDecoder.__new__(ex.HostDecoder)
        decoder.cfg, decoder.manifest = cfg, self.manifest
        decoder.w = {
            f"engram.tables.{i}": torch.arange(17 if i < 4 else 29)[:, None].expand(-1, 64)
            for i in range(8)
        }
        tokens = torch.tensor([[3, 0, 2047, 3]])
        left = torch.tensor([[5, 7]])
        indices = engram_v2_indices(tokens, (2, 3), 4, (17, 29), 2048, left_ctx=left, doc_bos=0)
        decoder.history = left[0].tolist()
        for pos, token in enumerate(tokens[0].tolist()):
            expected = torch.cat([decoder.w[f"engram.tables.{o * 4 + h}"][indices[o][h][0, pos]]
                                  for o in range(2) for h in range(4)])
            self.assertTrue(torch.equal(decoder.memory(token), expected))
            decoder.history = (decoder.history + [token])[-2:]

    def test_resident_directory_step_order_and_shared_704_tails(self):
        records = self.manifest["records"]
        resident = (self.out / "x5_resident.bin").read_bytes()
        self.assertEqual(resident[:16], b"T64X5R01" + struct.pack(">II", 5, 0))
        expected = [(records["emb"][p + "_offset"], records["emb"][p + "_bytes"])
                    for p in ("codes", "scales")]
        expected += [(records[n]["offset"], records[n]["bytes"])
                     for n in ("final_norm", "rope_cos", "rope_sin")]
        self.assertEqual([struct.unpack_from(">II", resident, 16 + i * 8) for i in range(5)], expected)
        for group in range(5):
            blob = (self.out / f"x5_g{group}.bin").read_bytes()
            for loop in range(2):
                for local in range(2):
                    step = group * 4 + loop * 2 + local
                    d = records[f"step.{step}"]
                    self.assertEqual(d["file"], f"x5_g{group}.bin")
                    self.assertEqual(struct.unpack_from(">f", blob, d["offset"])[0], step)
        for layer in (0, 9):
            blob = (self.out / f"x5_g{layer // 2}.bin").read_bytes()
            for part, shape, coord, wanted in (("wg", [704, 512], (703, 511), (7, 13)),
                                                ("wd", [512, 704], (511, 703), (-7, 17))):
                d = records[f"L{layer}.{part}"]
                self.assertEqual(d["shape"], shape)
                codes = blob[d["codes_offset"]:d["codes_offset"] + d["codes_bytes"]]
                scales = blob[d["scales_offset"]:d["scales_offset"] + d["scales_bytes"]]
                self.assertEqual(matrix_element(codes, scales, shape[0], *coord), wanted)

    def test_corrupted_manifest_file_sha_is_rejected(self):
        with self.altered_manifest() as manifest:
            manifest["files"]["x5_g0.bin"]["sha256"] = "0" * 64
            self.save_manifest(manifest)
            with self.assertRaisesRegex(ValueError, "digest/length mismatch: x5_g0.bin"):
                ex.read_records(self.out)

    def test_misaligned_manifest_record_is_rejected(self):
        with self.altered_manifest() as manifest:
            manifest["records"]["L0.E0.wg"]["codes_offset"] += 1
            self.save_manifest(manifest)
            with self.assertRaisesRegex(ValueError, "range/alignment"):
                ex.read_records(self.out)

    def test_rejects_aligned_expert_record_alias(self):
        """R1: unchanged file digests must not conceal a different expert binding."""
        with self.altered_manifest() as manifest:
            target = manifest["records"]["L0.E1.wg"]
            original = manifest["records"]["L0.E0.wg"]
            for part in ("codes", "scales"):
                target[f"{part}_offset"] = original[f"{part}_offset"]
            self.save_manifest(manifest)
            try:
                _, tensors = ex.read_records(self.out)
            except ValueError:
                return
            actual = tensors["L0.E1.wg"][63, 7].item()
            self.assertEqual(actual, 7 / 32768)
            self.assertNotEqual(actual, self.state["blocks.0.experts.w_gate_up"][1, 7, 63].item())
            self.fail("R1: E1 accepted E0's aligned codes/scales; expected 14/32768, decoded 7/32768")

    def test_float64_aux_overflow_rejected_at_export(self):
        """R2: finite input must not publish nonfinite float32 records."""
        state = dict(self.state)
        state["routers.0.weight"] = torch.full((10, 512), 1e40, dtype=torch.float64)
        out = Path(self.tmp.name) / "float64-overflow"
        try:
            manifest = ex.export_state_dict(state, self.cfg, out)
        except ValueError:
            return
        d = manifest["records"]["router.0"]
        value = struct.unpack_from(">f", (out / d["file"]).read_bytes(), d["offset"])[0]
        self.assertTrue(math.isinf(value))
        with self.assertRaisesRegex(ValueError, "nonfinite decoded record: router.0"):
            ex.read_records(out)
        self.fail("R2: export succeeded with FP32 infinity from finite FP64 1e40; read_records rejects it")


class RouterAdversarialTests(unittest.TestCase):
    def test_host_decoder_ties_match_source_and_keep_raw_gate(self):
        # Exercise HostDecoder.step itself with a zero compute body. Capture its
        # expert multipliers; compare routes/gates to the original model method.
        for logits in ([0.0] * 10, [0, 2, 0, 0, 2, 0, 0, 2, 0, 0],
                       [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]):
            with self.subTest(logits=logits):
                decoder = ex.HostDecoder.__new__(ex.HostDecoder)
                decoder.cfg = ex.cdb3_config(max_seq_len=4)
                z = torch.tensor(0.0)
                decoder.w = {"emb": z.expand(8192, 512), "rope_cos": torch.ones(4, 32),
                             "rope_sin": z.expand(4, 32), "final_norm": torch.ones(512),
                             "engram.h_norm.weight": torch.ones(512),
                             "engram.k_norm.weight": torch.ones(512),
                             "lookahead.default_h": torch.ones(512),
                             "lookahead.early_norm.weight": torch.ones(512),
                             "engram.k_proj": z.expand(512, 512), "engram.v_proj": z.expand(512, 512)}
                for layer in range(10):
                    p = f"L{layer}"
                    for name in ("attn_norm", "ffn_norm"):
                        decoder.w[p + "." + name] = torch.ones(512)
                    for name, rows in (("wq", 512), ("wk", 128), ("wv", 128), ("wo", 512)):
                        decoder.w[p + "." + name] = z.expand(rows, 512)
                for step in range(20):
                    decoder.w[f"step.{step}"] = z.expand(512)
                router = torch.zeros(10, 512)
                router[:, 0] = torch.tensor(logits)
                decoder.routers = router[None].expand(10, 10, 512)
                decoder.memory = lambda token: torch.zeros(512)
                calls = []

                def ffn(x, prefix):
                    calls.append(prefix)
                    return torch.ones(512) if ".E" in prefix else torch.zeros(512)

                decoder.ffn = ffn
                source = SimpleNamespace(cfg=decoder.cfg, routers=[SimpleNamespace(weight=router)] * 10)
                expected, gates, *_ = T64CSHybrid._route(source, 0, torch.ones(1, 512), collect_stats=False)
                decoder.reset()
                _, routes = decoder.step(0)
                self.assertEqual(routes, [expected.item()] * 10)
                expert_calls = [p for p in calls if ".E" in p]
                self.assertEqual(len(expert_calls), 20)
                self.assertTrue(all(p.endswith(f".E{expected.item()}") for p in expert_calls))
                self.assertLess(gates.item(), 1.0)
                # Observe the second step input, before its norm removes scale.
                norm_inputs = []
                real_norm = decoder.norm
                decoder.norm = lambda x, w: (norm_inputs.append(x.clone()) or real_norm(x, w))
                decoder.reset()
                decoder.step(0)
                # step 0: attention, FFN, early norm, Engram h/k norms;
                # step 1: attention input is the once-gated expert residual.
                self.assertTrue(torch.allclose(norm_inputs[5], torch.full((512,), gates.item())))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
