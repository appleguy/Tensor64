"""Exercise the cart encoder against a freshly trained, non-16K tokenizer."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def main():
    source = Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_control_v1/ce-kept-v2/kept.jsonl')
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    with source.open() as stream:
        tokenizer.train_from_iterator((json.loads(line)['messages'][0]['content'] for line in stream), trainer)
    assert tokenizer.get_vocab_size() == 600
    with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as tmp:
        path = Path(tmp)/'tokenizer.json'
        tokenizer.save(str(path))
        env = dict(os.environ, T64_TEST_TOKENIZER=str(path))
        subprocess.run([sys.executable, '-m',
            'benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_encode'], env=env, check=True)
    print('visitor variable-vocabulary (600) PASS')


if __name__ == '__main__': main()
