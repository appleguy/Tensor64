"""Differential ASCII controller input against the bound Rust tokenizer."""
import random
import string
import subprocess
import sys
from tokenizers import Tokenizer

tokenizer, binary = sys.argv[1:]
tok=Tokenizer.from_file(tokenizer)
tok.encode_special_tokens=True
rng=random.Random(64464)
alphabet=string.ascii_letters+string.digits+" -':;/()@#.,?!"
cases=['<|t64_eos|>', 'hello world', "what's this?", '  x  ', 'end ', 'a1b2']
cases += [''.join(rng.choice(alphabet) for _ in range(rng.randint(1,100))) for _ in range(500)]
for text in cases:
    got=list(map(int,subprocess.check_output([binary,text],text=True).split()))
    expected=tok.encode(text,add_special_tokens=False).ids
    if got!=expected: raise AssertionError((text,got,expected))
print(f'PASS: {len(cases)} ASCII prompts incl literal control vs SHA-bound tokenizer')
