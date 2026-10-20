"""Multi-root v2 corpus support (knowledge_v1): extra roots for new families; default behaviour unchanged."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.t64_quality.build_document_disjoint_corpus_v2 import build, sha_file
from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2
from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import build_eval_disjoint_sampler
from experiments.t64_quality.v2_training_adapter import (resolve_extra_roots, verify_compiled_v2,
                                                         verify_superset_root, sha256)
from experiments.t64_quality.train_t64cs import normalize_tokenizer_dir

TOK_JSON = Path(__file__).resolve().parent / "tokenizer.json"


def make_root(td: Path, name: str, family: str, n: int, extra_manifest=None):
    src = td / f"{name}.jsonl"
    with src.open("w") as f:
        for i in range(n):
            f.write(json.dumps({"text": f"{family} document number {i} says the sky is blue and grass is green.",
                                "source_group": f"{family}-{i}"}) + "\n")
    man = td / f"{name}_manifest.json"
    man.write_text(json.dumps({"schema": "t64-raw-document-source-list-v2", "tokenizer_sha256": sha_file(td / "tok" / "tokenizer.json"),
                               "require_source_groups": True,
                               "source_files": [{"path": str(src), "family": family, "sha256": sha_file(src)}]}))
    out = td / name
    build(man, td / "tok", out, val_ppm=200000, extra_manifest=extra_manifest)
    return out


class ExtraRootTests(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp())
        (self.td / "tok").mkdir()
        shutil.copy(TOK_JSON, self.td / "tok" / "tokenizer.json")
        self.tokjson = self.td / "tok" / "tokenizer.json"
        self.main = make_root(self.td, "main", "general", 40)
        self.extra = make_root(self.td, "extra", "facts", 40, {"english_only_no_code_screen": True})

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_default_single_root_unchanged(self):
        s = DocumentMaskedSamplerV2(self.main, "train", 16, {"general": 1.0})
        self.assertEqual(s.family_roots, {})
        with self.assertRaises(ValueError):  # a family absent from the root still fails closed
            DocumentMaskedSamplerV2(self.main, "train", 16, {"general": 0.5, "facts": 0.5})

    def test_multi_root_sampler_and_mix(self):
        import torch
        fr = {"facts": self.extra}
        s = DocumentMaskedSamplerV2(self.main, "train", 16, {"general": 0.5, "facts": 0.5}, family_roots=fr)
        self.assertEqual(sorted(s.names), ["facts", "general"])
        seen = set()
        for _ in range(20):
            x, y, left, n = s.batch(8, torch.device("cpu"))
            self.assertEqual(x.shape, (8, 16))
        # sampling frequency follows the mix weights
        picks = s.rng.choice(len(s.names), size=4000, p=s.probs)
        self.assertAlmostEqual(float((picks == s.names.index("facts")).mean()), 0.5, delta=0.05)

    def test_exclusion_wrapper_extra_family_has_no_pinned_list(self):
        ex = {"train": {"general": set(), "reasoning": set()}, "val": {"general": set(), "reasoning": set()}}
        s, st = build_eval_disjoint_sampler(self.main, "train", 16, {"general": 1.0, "facts": 1.0}, 0, 8192, 1, ex,
                                            family_roots={"facts": self.extra})
        self.assertEqual(st["facts"]["documents_excluded"], 0)
        with self.assertRaises(ValueError):  # without family_roots the extra family is not found in the main root
            build_eval_disjoint_sampler(self.main, "train", 16, {"general": 1.0, "facts": 1.0}, 0, 8192, 1, ex)

    def test_resolve_extra_roots(self):
        r = resolve_extra_roots([self.extra], self.tokjson)
        self.assertEqual(set(r), {"facts"})
        self.assertEqual(r["facts"][2], sha_file(self.extra / "build_manifest.json"))
        self.assertEqual(resolve_extra_roots(None, self.tokjson), {})
        with self.assertRaises(ValueError):  # missing english_only_no_code_screen
            resolve_extra_roots([self.main.parent / "main"], self.tokjson, main_families=())
        with self.assertRaises(ValueError):  # family collision with main families
            resolve_extra_roots([self.extra], self.tokjson, main_families=("facts",))
        with self.assertRaises(ValueError):  # same family twice
            resolve_extra_roots([self.extra, self.extra], self.tokjson)

    def test_tokenizer_json_file_path_normalizes_for_v2_training_startup(self):
        tokenizer_dir = normalize_tokenizer_dir(self.tokjson)
        self.assertEqual(tokenizer_dir, self.tokjson.parent)
        self.assertEqual(normalize_tokenizer_dir(tokenizer_dir), tokenizer_dir)
        tokenizer_file = tokenizer_dir / "tokenizer.json"
        extra = resolve_extra_roots([self.extra], tokenizer_file)
        self.assertEqual(set(extra), {"facts"})
        self.assertTrue(verify_compiled_v2(self.main, tokenizer_file))

    def test_corruption_detected(self):
        with open(self.extra / "train_facts.bin", "r+b") as f:
            f.write(b"\xff\xff")
        with self.assertRaises(ValueError):
            resolve_extra_roots([self.extra], self.tokjson)

    def test_superset_root_verifier_checks_schema_tokenizer_size_and_hashes(self):
        root = self.td / "superset"
        root.mkdir()
        payload = root / "payload.bin"
        payload.write_bytes(b"immutable training bytes")
        manifest = {"schema": "t64-document-superset-root-v1", "pretrain_only": True,
                    "tokenizer": {"sha256": sha256(self.tokjson)},
                    "files": {"payload.bin": {"bytes": payload.stat().st_size,
                                                "sha256": sha256(payload)}}}
        (root / "build_manifest.json").write_text(json.dumps(manifest))
        receipt = verify_superset_root(root, self.tokjson)
        self.assertEqual(receipt, sha256(root / "build_manifest.json"))
        manifest["pretrain_only"] = False
        (root / "build_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "pretrain_only"):
            verify_superset_root(root, self.tokjson)
        manifest["pretrain_only"] = True
        manifest["tokenizer"]["sha256"] = "0" * 64
        (root / "build_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            verify_superset_root(root, self.tokjson)
        manifest["tokenizer"]["sha256"] = sha256(self.tokjson)
        (root / "build_manifest.json").write_text(json.dumps(manifest))
        payload.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            verify_superset_root(root, self.tokjson)


if __name__ == "__main__":
    unittest.main()
