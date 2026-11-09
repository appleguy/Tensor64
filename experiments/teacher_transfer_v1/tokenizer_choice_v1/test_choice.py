import json
import tempfile
import unittest
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from choice import build
from train import byte_alphabet


class ChoiceTests(unittest.TestCase):
    def test_subset_and_roundtrip(self):
        teacher = Tokenizer(models.BPE())
        teacher.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        teacher.decoder = decoders.ByteLevel()
        texts = ['banana bandana hello world! é 😀', 'banana bananas hello'] * 30
        teacher.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=300, min_frequency=1, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'teacher.json'
            teacher.save(str(source))
            original = json.loads(source.read_text())
            size = min(280, len(original['model']['vocab']) + 9)
            doc = build(source, texts, size)
            self.assertEqual(len(doc['model']['vocab']), size)
            self.assertTrue(set(byte_alphabet().values()) <= doc['model']['vocab'].keys())
            merges = [tuple(x) for x in original['model']['merges']]
            chosen = [tuple(x) for x in doc['model']['merges']]
            self.assertEqual(chosen, [m for m in merges if all(x in doc['model']['vocab'] for x in (*m, ''.join(m)))])
            tok = Tokenizer.from_str(json.dumps(doc, ensure_ascii=False))
            tok.encode_special_tokens = True
            for text in texts + ['\x00\n東京😀 <|t64_bos|>']:
                self.assertEqual(tok.decode(tok.encode(text, add_special_tokens=False).ids, skip_special_tokens=False), text)

if __name__ == '__main__': unittest.main()
