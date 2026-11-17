"""bytes/token on the first 1 MB of FineWeb text (mix8k_fineweb_1m.input.jsonl docs) per tokenizer.json: bpt_fineweb.py TOK...."""
import json, sys
from tokenizers import Tokenizer
SRC = '/Volumes/NVM/Tensor64-Private/working/b-856u0/mix8k_fineweb_1m.input.jsonl'
text = ''
for l in open(SRC):
    text += json.loads(l)['text'] + '\n'
    if len(text.encode()) >= 1_000_000:
        break
b = text.encode()[:1_000_000].decode('utf-8', 'ignore')
n = len(b.encode())
for p in sys.argv[1:]:
    t = len(Tokenizer.from_file(p).encode(b).ids)
    print(f'{p}\t{n} bytes\t{t} tok\t{n / t:.3f} bytes/tok')
