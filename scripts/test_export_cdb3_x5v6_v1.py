#!/usr/bin/env python3
"""CPU-only CDB3 exporter checks; full random-8K acceptance with --acceptance.

  python scripts/test_export_cdb3_x5v6_v1.py --acceptance --evidence-dir \
      /Volumes/NVM/Tensor64-Private/working/sco587-random-v1

No checkpoint from A2, corpus, lockbox, GPU or physical console is used. The
acceptance fixture uses the full CDB3 compute graph and reduced prime Engram
tables, with nonzero randomized value projection to exercise learned memory.
The reference is the unmodified class's QAT forward (FP32 tile/row scales);
the decoder consumes Q15/FP16 scales from the exported records. A second check
uses the class with the dequantized exported state and QAT OFF, isolating graph
and mapping errors from quantization. Both must agree on routes and tokens for
strict acceptance. --record-reference-only runs just the latter and DOES NOT
claim original-QAT parity; quantization can change discrete routes/tokens.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t64_quality.engram_v2 import engram_v2_indices
from experiments.t64_quality.t64cs_hybrid import T64CSHybrid
from scripts import export_cdb3_x5v6_v1 as ex

SCRATCH = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")


class QuantizationTests(unittest.TestCase):
    def test_tile_order_and_quantization_bound(self):
        # Vary row lanes, input groups and nibble positions independently.
        a = (torch.arange(16 * 128).view(16, 128).float() % 113 - 56) / 4096
        c, s, metrics = ex.quantize_matrix(a)
        w = ex.dequantize_matrix(c, s, a.shape)
        self.assertEqual(len(c), a.numel() // 2)
        self.assertEqual(len(s), 8)
        self.assertLessEqual((w - a).abs().max().item(), metrics["max_error_bound"] + 1e-7)
        # Independently locate a word: col-group, row-tile, j (four
        # columns), row-lane. Do not use the exporter's unpacker here.
        for row, col in ((0, 0), (7, 63), (8, 64), (15, 127), (11, 70)):
            index = (col // 64 * 2 + row // 8) * 128 + (col % 64 // 4) * 8 + row % 8
            word = struct.unpack_from(">H", c, index * 2)[0]
            code = ((word >> (4 * (col % 4))) & 15) - 8
            scale = struct.unpack_from(">H", s, (col // 64 * 2 + row // 8) * 2)[0] / 32768
            self.assertEqual(w[row, col].item(), code * scale)

    def test_zero_ties_and_scale_limits(self):
        zero = torch.zeros(8, 64)
        c, s, _ = ex.quantize_matrix(zero)
        self.assertEqual(s, b"\0\1")
        self.assertTrue(torch.equal(ex.dequantize_matrix(c, s, zero.shape), zero))
        # An exactly representable scale, ties-to-even, and signed codes.
        a = zero.clone()
        a[0, :7] = torch.tensor([7, -7, 0.5, 1.5, -0.5, -1.5, 2.5]) / 32768
        c, s, _ = ex.quantize_matrix(a)
        w = ex.dequantize_matrix(c, s, a.shape)
        self.assertEqual((w[0, :7] * 32768).tolist(), [7, -7, 0, 2, 0, -2, 2])
        for a in (torch.full((8, 64), 8.0), torch.full((8, 64), float("nan"))):
            with self.assertRaises(ValueError):
                ex.quantize_matrix(a)

    def test_preserves_training_qat_codes(self):
        from experiments.t64_quality.model import fake_quantize_tile_int4
        from experiments.t64_quality.e2e_decoder_v1.blobfmt import unpack_tiles
        torch.manual_seed(83)
        a = torch.randn(16, 128) * 0.02
        c, s, _ = ex.quantize_matrix(a)
        codes, _ = unpack_tiles(c, s, 16, 128)
        tiles = a.view(2, 8, 2, 64).permute(0, 2, 1, 3)
        scale = (tiles.abs().amax(dim=(-2, -1), keepdim=True) / 7).clamp_min(1e-8)
        fq = fake_quantize_tile_int4(a).view(2, 8, 2, 64).permute(0, 2, 1, 3)
        expected = (fq / scale).round().permute(0, 2, 1, 3).reshape(16, 128).to(torch.int8)
        self.assertTrue(torch.equal(torch.from_numpy(codes), expected))

    def test_engram_rows_sector_tails_and_zero(self):
        torch.manual_seed(17)
        a = torch.randn(37, 64) * 0.02
        a[0].zero_()
        a[1].fill_(1e-10)
        for bits in (4, 8, 16):
            with self.subTest(bits=bits):
                packed, d = ex.pack_table(a, bits)
                restored = ex.unpack_table(packed, a.shape, bits)
                self.assertEqual(len(packed), math.ceil(37 / d["rows_per_sector"]) * 512)
                self.assertTrue(torch.equal(restored[0], a[0]))
                self.assertLessEqual((restored - a).abs().max().item(), d["max_error_bound"] + 1e-7)
                # The prime tail's actual values survive sector rounding.
                self.assertGreater(restored[-1].abs().max().item(), 0)
                self.assertLessEqual(d["max_bound_ratio"], 1.00001)

    def test_engram_int4_existing_row_abi(self):
        a = torch.zeros(2, 64)
        a[0, :4] = torch.tensor([-7, 7, -1, 1]) / 32
        blob, _ = ex.pack_table(a, 4)
        # High nibble = even offset-binary code, low = odd; BE scale at 32.
        self.assertEqual(blob[:2], bytes([0x1f, 0x79]))
        self.assertEqual(struct.unpack_from(">e", blob, 32)[0], 1 / 32)
        self.assertEqual(blob[34:66], b"\x88" * 32)

    def test_hash_is_order_and_dtype_bound(self):
        a = {"b": torch.tensor([2.0]), "a": torch.tensor([1.0])}
        self.assertEqual(ex.state_dict_sha256(a), ex.state_dict_sha256(dict(reversed(list(a.items())))))
        self.assertNotEqual(ex.state_dict_sha256(a), ex.state_dict_sha256({"a": a["a"].double(), "b": a["b"]}))

    def test_unsupported_graph_is_explicit(self):
        cfg = ex.cdb3_config()
        cfg.shared_ffn_hidden = 672
        with self.assertRaisesRegex(ValueError, "shared_ffn_hidden"):
            ex.validate_config(cfg)
        cfg = ex.cdb3_config(rows=(16, 28))
        self.assertEqual(ex.validate_config(cfg)["rows"], [17, 29])


def compare_roundtrip(source, restored, manifest):
    """Compare every exported tensor slice, including each asymmetric expert."""
    errors = {}
    for name, d in manifest["records"].items():
        key = d["source_key"]
        if key == "@derived":
            continue
        a, b = source[key], restored[key]
        if "step" in d:
            a, b = a[d["step"]], b[d["step"]]
        if d.get("expert") is not None:
            a, b = a[d["expert"]], b[d["expert"]]
            if d["part"] == "wg":
                a, b = a[:, :640], b[:, :640]
            elif d["part"] == "wu":
                a, b = a[:, 640:], b[:, 640:]
        error = (a.float() - b.float()).abs().max().item()
        tolerance = d.get("max_error_bound", 0.0)
        if error > tolerance + 1e-7 or abs(error - d["max_abs_error"]) > 2e-7:
            raise AssertionError(f"tensor round-trip mismatch {name}: {error} / {tolerance}")
        errors[name] = dict(max_abs_error=error, tolerance=tolerance)
    return errors


@torch.inference_mode()
def decode_parity(model, decoder, prompts, steps=16):
    original_route = model._route
    captured = {}

    def capture(router, h, *args, **kwargs):
        result = original_route(router, h, *args, **kwargs)
        captured[router] = result[0].reshape(-1).tolist()
        return result

    model._route = capture
    results = []
    try:
        for prompt in prompts:
            decoder.reset()
            prefix = list(prompt)
            host_routes = []
            for token in prompt:
                host_logits, routes = decoder.step(token)
                host_routes.append(routes)
            tokens, all_routes, max_logit_error = [], [], 0.0
            for step in range(steps):
                captured.clear()
                reference, _ = model(torch.tensor([prefix], dtype=torch.long))
                source_routes = [[captured[r][p] for r in range(10)] for p in range(len(prefix))]
                # Check all prefill positions as well as each generated step.
                if source_routes != host_routes:
                    mismatch = [(p, r, source_routes[p][r], host_routes[p][r])
                                for p in range(len(prefix)) for r in range(10)
                                if source_routes[p][r] != host_routes[p][r]]
                    raise AssertionError(f"route parity failed at decode step {step}: {mismatch[:8]}")
                expected = int(reference[0, -1].argmax())
                actual = int(host_logits.argmax())
                if actual != expected:
                    raise AssertionError(f"greedy parity failed at decode step {step}: {actual} != {expected}")
                max_logit_error = max(max_logit_error, (reference[0, -1] - host_logits).abs().max().item())
                tokens.append(actual)
                all_routes.append(host_routes[-1])
                if step + 1 < steps:
                    prefix.append(expected)
                    host_logits, routes = decoder.step(expected)
                    host_routes.append(routes)
            results.append(dict(prompt=prompt, greedy_tokens=tokens, routes=all_routes,
                                max_logit_abs_error=max_logit_error))
    finally:
        model._route = original_route
    return results


def random_model(seed):
    torch.manual_seed(seed)
    cfg = ex.cdb3_config()
    model = T64CSHybrid(cfg).cpu().eval()
    model.collect_stats = False
    model.engram.collect_stats = False
    # The class zero-initializes Wv. Randomize it for a stronger memory test;
    # also vary the learned norms so swapping/omitting them cannot pass.
    with torch.no_grad():
        model.engram.v_proj.weight.normal_(0, 0.005)
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.9, 1.1)
    model.enable_qat(True)
    return model


@torch.inference_mode()
def diagnose_records(evidence_dir: Path, seed=1996):
    """Distinguish original QAT scale rounding from a graph/mapping defect."""
    model = random_model(seed)
    manifest, _ = ex.read_records(evidence_dir / "records")
    if ex.state_dict_sha256(model.state_dict()) != manifest["source_state_dict_sha256"]:
        raise AssertionError("diagnostic source does not match exported fixture")
    decoder = ex.HostDecoder(evidence_dir / "records")
    prompts = [[2, 17, 233, 4097], [8191, 31, 1024, 7, 73]]
    results = {}
    for mode in ("original_qat", "reloaded_records"):
        if mode == "reloaded_records":
            model.load_state_dict(ex.reload_state_dict(evidence_dir / "records"), strict=True)
            model.enable_qat(False)
        cases = []
        for prompt in prompts:
            captured = {}
            original_route = model._route

            def capture(router, h, *args, **kwargs):
                result = original_route(router, h, *args, **kwargs)
                captured[router] = (result[0].reshape(-1).tolist(),
                                    torch.nn.functional.linear(h, model.routers[router].weight))
                return result

            model._route = capture
            try:
                ref, _ = model(torch.tensor([prompt]))
            finally:
                model._route = original_route
            decoder.reset()
            mismatches = []
            for pos, token in enumerate(prompt):
                logits, routes = decoder.step(token)
                for r in range(10):
                    expected = captured[r][0][pos]
                    if expected != routes[r]:
                        values = captured[r][1][pos]
                        top = values.topk(2).values
                        mismatches.append(dict(pos=pos, router=r, expected=expected, actual=routes[r],
                            source_logit_margin=float(top[0] - top[1])))
            cases.append(dict(prompt=prompt, route_mismatches=mismatches,
                max_logit_abs_error=float((ref[0, -1] - logits).abs().max()),
                source_greedy=int(ref[0, -1].argmax()), record_greedy=int(logits.argmax())))
        results[mode] = cases
    (evidence_dir / "quantization_diagnostic.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


def run_acceptance(evidence_dir: Path, seed=1996, *, record_reference_only=False):
    start = time.monotonic()
    model = random_model(seed)
    cfg = model.cfg
    evidence_dir.mkdir(parents=True, exist_ok=True)
    records_dir = evidence_dir / "records"
    manifest = ex.export_state_dict(model.state_dict(), cfg, records_dir)
    print("exported full CDB3 random 8K fixture", flush=True)
    restored = ex.reload_state_dict(records_dir)
    errors = compare_roundtrip(model.state_dict(), restored, manifest)
    print(f"round-trip verified: {len(errors)} tensor records", flush=True)
    decoder = ex.HostDecoder(records_dir)
    prompts = [[2, 17, 233, 4097], [8191, 31, 1024, 7, 73]]
    # Hash reference is independent of HostDecoder's integer implementation.
    left_ctx = torch.tensor([[29, 61]], dtype=torch.long)
    for prompt in prompts:
        ids = torch.tensor([prompt])
        for left in (None, left_ctx):
            indices = engram_v2_indices(ids, [2, 3], 4, manifest["engram"]["rows"], 8192, left)
            decoder.reset(None if left is None else left[0].tolist())
            for pos, token in enumerate(prompt):
                expected = torch.cat([decoder.w[f"engram.tables.{oi * 4 + h}"][int(indices[oi][h][0, pos])]
                                      for oi in range(2) for h in range(4)])
                torch.testing.assert_close(decoder.memory(token), expected, rtol=0, atol=0)
                decoder.history = (decoder.history + [token])[-2:]
    print("Engram hash, left-context and sector-tail checks passed", flush=True)
    source_parity, source_error = None, None
    if not record_reference_only:
        try:
            source_parity = decode_parity(model, decoder, prompts)
            print("original QAT forward: routes and 2 x 16 greedy tokens match", flush=True)
        except AssertionError as error:
            source_error = str(error)
            print("original QAT parity FAILED: " + source_error, flush=True)
    model.load_state_dict(restored, strict=True)
    model.enable_qat(False)
    del restored
    gc.collect()
    record_parity = decode_parity(model, decoder, prompts)
    print("reloaded record forward: routes and 2 x 16 greedy tokens match", flush=True)
    # Exercise digest failure and refusal to overwrite without changing output.
    try:
        ex.export_state_dict(model.state_dict(), cfg, records_dir)
    except FileExistsError:
        pass
    else:
        raise AssertionError("export overwrote an existing result")
    aux = records_dir / "x5_aux.bin"
    with aux.open("r+b") as f:
        f.seek(64)
        before = f.read(1)
        f.seek(64)
        f.write(bytes([before[0] ^ 1]))
    try:
        try:
            ex.read_records(records_dir)
        except ValueError as error:
            if "digest/length" not in str(error):
                raise
        else:
            raise AssertionError("corrupt record accepted")
    finally:
        with aux.open("r+b") as f:
            f.seek(64)
            f.write(before)
    status = "record_reference_passed" if record_reference_only else ("failed_source_qat_parity" if source_error else "passed")
    result = dict(schema="sco587-cdb3-export-acceptance-v1", status=status, evidence="HOST / UNCLEAN",
        seed=seed, random_weights_only=True, real_a2_checkpoint_tested=False,
        full_cdb3_compute_geometry=True, reduced_engram_rows=manifest["engram"]["rows"],
        randomized_nonzero_engram_value_projection=True, source_qat_enabled=True,
        source_state_dict_sha256=manifest["source_state_dict_sha256"],
        records_dir=str(records_dir), tensor_roundtrip=errors,
        original_qat_forward=source_parity, original_qat_failure=source_error,
        original_qat_test_skipped=record_reference_only, reloaded_record_forward=record_parity,
        engram_hash_left_context_checks=True,
        elapsed_seconds=time.monotonic() - start, residuals=ex.RESIDUALS,
        limitations=manifest["runtime"])
    name = "record-reference.json" if record_reference_only else "acceptance.json"
    (evidence_dir / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in (
        "tensor_roundtrip", "original_qat_forward", "reloaded_record_forward", "residuals", "limitations")}))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--acceptance", action="store_true")
    modes.add_argument("--diagnose-records", action="store_true")
    p.add_argument("--record-reference-only", action="store_true")
    p.add_argument("--evidence-dir", type=Path)
    p.add_argument("--seed", type=int, default=1996)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    if args.record_reference_only and not args.acceptance:
        p.error("--record-reference-only requires --acceptance")
    torch.set_num_threads(args.threads)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    # All fixture scratch goes on visible NVM, never the system temp volume.
    tempfile.tempdir = str(SCRATCH)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(QuantizationTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.diagnose_records:
        if args.evidence_dir is None:
            p.error("--diagnose-records requires --evidence-dir")
        diagnose_records(args.evidence_dir, args.seed)
        return 0
    if args.acceptance:
        if args.evidence_dir is None:
            p.error("--acceptance requires durable --evidence-dir")
        result = run_acceptance(args.evidence_dir, args.seed, record_reference_only=args.record_reference_only)
        if result["original_qat_failure"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
