"""CPU contract tests for the LFM2.5 Base 16K tokenizer transplant builder."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lfm25_vocab16k_builder_v1 as builder


class LFM25Vocab16KBuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source, cls.candidate, cls.configs = builder._load_model_inputs()
        _rank, _host, counts = builder._train_receipt_metadata()
        cls.target, cls.details = builder.build_special_preserving_candidate(
            cls.source, cls.candidate, counts
        )
        cls.source_vocab, cls.source_by_id = builder.effective_vocab(cls.source)
        cls.target_vocab, cls.target_by_id = builder.effective_vocab(cls.target)
        cls.encoder = builder.ByteLevelBPE(cls.target)

    def test_pinned_effective_vocabularies_and_native_added_tokens(self) -> None:
        self.assertEqual(len(self.source_by_id), 125_017)
        self.assertEqual(len(self.target_by_id), 16_384)
        self.assertEqual(set(self.target_by_id), set(range(16_384)))
        self.assertEqual(len(self.target["added_tokens"]), 124)
        self.assertEqual(self.details["reserved_added_token_row_count"], 122)
        source_added = {item["content"]: item for item in self.source["added_tokens"]}
        target_added = {item["content"]: item for item in self.target["added_tokens"]}
        self.assertEqual(set(target_added), set(source_added))
        for content, item in source_added.items():
            self.assertEqual({k: v for k, v in target_added[content].items() if k != "id"},
                             {k: v for k, v in item.items() if k != "id"})
            self.assertEqual(target_added[content]["id"], self.target_vocab[content])
        self.assertIsNone(self.target["model"].get("unk_token"))
        self.assertEqual(self.target["model"].get("ignore_merges"), True)
        self.assertFalse(self.target["model"].get("byte_fallback", False))
        self.assertEqual(self.target["pre_tokenizer"], self.source["pre_tokenizer"])
        self.assertEqual(self.target["normalizer"], self.source["normalizer"])
        self.assertEqual(self.target["decoder"], self.source["decoder"])
        self.assertEqual(self.target["post_processor"], self.source["post_processor"])
        for byte_glyph in builder.BYTE_TO_UNICODE.values():
            self.assertIn(byte_glyph, self.target_vocab)

    def test_special_ids_and_two_compatible_model_configs(self) -> None:
        special = builder.model_special_ids(
            self.target_vocab,
            (item["content"] for item in self.target["added_tokens"]),
        )
        self.assertEqual(special["pad"], self.target_vocab["<|pad|>"])
        self.assertEqual(special["bos"], self.target_vocab["<|startoftext|>"])
        self.assertEqual(special["eos"], self.target_vocab["<|im_end|>"])
        self.assertEqual(special["turn_start"], self.target_vocab["<|im_start|>"])
        self.assertEqual(special["turn_end"], self.target_vocab["<|im_end|>"])
        self.assertEqual(special["end_of_text"], self.target_vocab["<|endoftext|>"])
        self.assertEqual(special["eot"], special["eos"])
        self.assertNotEqual(special["end_of_text"], special["eos"])
        self.assertEqual(len(special["special_token_strings"]), 124)

        for key in ("8b", "24b"):
            source_config = self.configs[key]["config"]
            source_tokenizer_config = self.configs[key]["tokenizer_config"]
            config, tokenizer_config = builder._target_config_and_tokenizer_config(
                source_config, source_tokenizer_config, self.target_vocab
            )
            self.assertEqual(config["vocab_size"], 16_384)
            self.assertEqual(config["hidden_size"], 2_048)
            self.assertTrue(config["tie_word_embeddings"])
            self.assertEqual(config["bos_token_id"], special["bos"])
            self.assertEqual(config["eos_token_id"], special["eos"])
            self.assertEqual(config["pad_token_id"], special["pad"])
            self.assertEqual(tokenizer_config["bos_token"], "<|startoftext|>")
            self.assertEqual(tokenizer_config["eos_token"], "<|im_end|>")
            self.assertEqual(tokenizer_config["pad_token"], "<|pad|>")
            for key_name in ("is_local", "local_files_only"):
                self.assertEqual(tokenizer_config.get(key_name), source_tokenizer_config.get(key_name))

        self.assertNotEqual(
            self.source_vocab["<|pad|>"], self.target_vocab["<|pad|>"]
        )
        self.assertNotEqual(self.source_by_id[2], self.target_by_id[2])

    def test_bytelevel_merge_and_added_token_roundtrips(self) -> None:
        for text in builder.SAMPLE_TEXTS.values():
            with self.subTest(text=text):
                ids = self.encoder.encode(text)
                self.assertTrue(ids)
                self.assertEqual(self.encoder.decode(ids), text)
        self.assertEqual(
            self.encoder.encode("<think>"), [self.target_vocab["<think>"]]
        )
        self.assertEqual(
            self.encoder.encode("<|im_start|>"), [self.target_vocab["<|im_start|>"]]
        )

        # With ignore_merges=true a complete vocabulary match takes precedence.
        direct_piece = next(token for token in self.target_vocab if len(token) > 1)
        self.assertEqual(
            self.encoder.merge_mapped_piece_ids(direct_piece),
            [self.target_vocab[direct_piece]],
        )

    def test_real_row_map_and_synthetic_fallback_tying_logits(self) -> None:
        source_encoder = builder.ByteLevelBPE(self.source)
        row_plan = builder.build_row_map(
            self.source_vocab,
            self.target_vocab,
            source_encoder.decompose_piece_ids,
            target_added_tokens={item["content"] for item in self.target["added_tokens"]},
        )
        self.assertEqual(len(row_plan), 16_384)
        self.assertEqual(sum(row.kind == "exact" for row in row_plan), 16_384)
        self.assertEqual(row_plan[0].target_id, 0)

        fixture = builder.run_synthetic_fixture()
        self.assertEqual(fixture["status"], "PASS")
        self.assertTrue(fixture["weight_tied_by_identity"])
        self.assertEqual(fixture["logit_width"], fixture["config_vocab_size"])
        self.assertEqual(fixture["decomposed_new_piece_row"], [3.0, 5.0])

        source = builder.params_and_storage(128_000, 2_048)
        target = builder.params_and_storage(16_384, 2_048)
        self.assertEqual(source["unique_tied_embedding_parameters"], 262_144_000)
        self.assertEqual(target["unique_tied_embedding_parameters"], 33_554_432)
        self.assertEqual(source["unique_tied_embedding_parameters"] - target["unique_tied_embedding_parameters"],
                         228_589_568)
        self.assertAlmostEqual(1 - target["unique_tied_embedding_parameters"] / source["unique_tied_embedding_parameters"],
                               0.872)

    def test_effective_vocab_rejects_id_collisions_and_fallback_requires_source_pieces(self) -> None:
        bad = {"model": {"vocab": {"a": 0, "b": 0}}, "added_tokens": []}
        with self.assertRaisesRegex(ValueError, "collision"):
            builder.effective_vocab(bad)

        with self.assertRaisesRegex(ValueError, "no source rows"):
            builder.build_row_map({"a": 0}, {"z": 0}, lambda _token: [])

        invalid_unknown = copy.deepcopy(self.target)
        invalid_unknown["model"]["unk_token"] = "<unk>"
        with self.assertRaisesRegex(ValueError, "unknown token"):
            builder.ByteLevelBPE(invalid_unknown)


if __name__ == "__main__":
    unittest.main()
