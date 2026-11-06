"""Compare real Ares commits with the independent, unchanged CPU core.
The tokenizers binding provides oracle tokenization, not generation.
"""
import json
from pathlib import Path
import subprocess
import sys
from tokenizers import Tokenizer

repo, out = map(Path, sys.argv[1:3])
indices = [int(sys.argv[3])-1] if len(sys.argv)>3 else [0, 8, 23]
g1 = Path('/Volumes/NVM/Tensor64-Private/working/sco292_l110_historical_256_builds_native_20261101/build_1')
tok = Tokenizer.from_file('/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer/tokenizer.json')
menu = json.loads((repo/'persona/ultra/convention_v1/booth_menu.json').read_text())['questions']
proof = {'evidence_class': 'HOST / ARES_EMULATOR', 'kernel': 'G1 historical L110 / context 256', 'prompts': []}
for index in indices:
    question = menu[index]
    directory = out/f'live-bm{index+1}'
    ids = tok.encode(question['text'], add_special_tokens=False).ids
    prompt = directory/'prompt_ids.txt'
    prompt.write_text(' '.join(map(str, ids))+'\n')
    result = subprocess.run([str(out/'host_reference'), str(g1/'build/obj/fsroot/weights.bin'), str(prompt), '64', '/Volumes/NVM/Tensor64-Private/working/t64q1/engram_tables_l110.bin'], capture_output=True, text=True, timeout=120, check=True)
    (directory/'host-reference.txt').write_text(result.stdout)
    expected = [int(line.split()[0]) for line in result.stdout.splitlines()]
    if 0 in expected:
        expected = expected[:expected.index(0)]
    actual = list(map(int, (directory/'committed_ids.txt').read_text().split()))
    if not actual or actual != expected:
        raise AssertionError((question['id'], actual, expected))
    receipt = json.loads((directory/'ares.stdout').read_text().splitlines()[-1])
    if not receipt['live_backend'] or receipt['heap_max'] > 8357228:
        raise AssertionError('missing runtime or memory fit')
    proof['prompts'].append({'menu_id': question['id'], 'committed_tokens': len(actual), 'token_identity': 'PASS', 'rdram_high_water_bytes': receipt['heap_max']})
(out/('live-parity.json' if len(indices)==3 else f'live-parity-bm{indices[0]+1}.json')).write_text(json.dumps(proof, indent=2)+'\n')
print(f'PASS: {len(indices)} menu question(s) match HOST reference token-for-token in Ares')
