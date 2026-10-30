from __future__ import annotations

import unittest

from experiments.teacher_transfer_v1 import lfm25_vocab16k_heal_train_v1 as trainer


class FakeEncoding:
    def __init__(self, ids, offsets):
        self.ids = ids
        self.offsets = offsets


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return FakeEncoding(list(range(len(text))), [(i, i + 1) for i in range(len(text))])


class FakeParameter:
    def __init__(self, size=16_384 * 2048):
        self.shape = (16_384, 2048)
        self.device = "cpu"
        self.requires_grad = True
        self._data_ptr = id(self)
        self.size = size

    def data_ptr(self):
        return self._data_ptr

    def requires_grad_(self, value):
        self.requires_grad = value
        return self

    def numel(self):
        return self.size


class FakeEmbedding:
    def __init__(self, weight):
        self.weight = weight


class FakeModel:
    def __init__(self, tied=True):
        self.weight = FakeParameter()
        self.input = FakeEmbedding(self.weight)
        self.output = FakeEmbedding(self.weight if tied else FakeParameter())
        self.config = type("Config", (), {"tie_word_embeddings": tied})()
        self.other = FakeParameter(size=12)

    def parameters(self):
        return [self.input.weight, self.output.weight, self.other]

    def requires_grad_(self, value):
        for parameter in self.parameters():
            parameter.requires_grad_(value)
        return self

    def get_input_embeddings(self):
        return self.input

    def get_output_embeddings(self):
        return self.output


class HealTrainTests(unittest.TestCase):
    def test_byte_offsets_cover_multibyte_utf8(self):
        self.assertEqual(trainer._char_to_byte_offsets("aβcd"), [0, 1, 3, 4, 5])

    def test_token_blocks_record_exact_source_byte_spans(self):
        rows = [{"text": "aβcd"}]
        blocks, stats = trainer.build_token_blocks(rows, CharacterTokenizer(), 2)
        self.assertEqual([block["input_ids"] for block in blocks], [[0, 1], [2, 3]])
        self.assertEqual([block["source_span_utf8_bytes"] for block in blocks], [3, 2])
        self.assertEqual(stats["input_tokens"], 4)
        self.assertEqual(stats["target_tokens_per_epoch"], 2)
        self.assertEqual(stats["context_span_utf8_bytes_per_epoch"], 5)

    def test_trainable_parameter_is_only_tied_vocabulary_table(self):
        model = FakeModel(tied=True)
        weight, count = trainer.enable_only_tied_vocab_parameter(model)
        self.assertIs(weight, model.output.weight)
        self.assertEqual(count, 16_384 * 2048)
        unique_trainable = {id(p): p for p in model.parameters() if p.requires_grad}
        self.assertEqual(list(unique_trainable.values()), [weight])

    def test_untied_or_mismatched_vocab_table_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not the expected tied 16K table"):
            trainer.enable_only_tied_vocab_parameter(FakeModel(tied=False))

    def test_ids_outside_target_vocab_are_rejected(self):
        class BadTokenizer:
            def encode(self, text, add_special_tokens=False):
                return FakeEncoding([16_384, 4], [(0, 1), (1, 2)])

        with self.assertRaisesRegex(ValueError, "outside the resized vocabulary"):
            trainer.build_token_blocks([{"text": "ab"}], BadTokenizer(), 2)


if __name__ == "__main__":
    unittest.main()
