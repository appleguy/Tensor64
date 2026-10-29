#!/usr/bin/env python3
"""Optional direct CPU parity with canonical engram_v2_indices, no model or data."""
import ast
import json
from pathlib import Path

import torch

from replay import ARCH, CANONICAL, ENGRAM, HERE, Config, dump

torch.set_num_threads(1)
cfg = Config(json.loads((CANONICAL / ARCH).read_text()))
tree = ast.parse((CANONICAL / ENGRAM).read_text())
names = {'_splitmix', 'hash_multipliers', 'engram_v2_indices'}
tree.body = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + [
    n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
ns = {'torch': torch, '_U32': 0xffffffff}
exec(compile(ast.fix_missing_locations(tree), '<canonical engram_v2_indices>', 'exec'), ns)
fn = ns['engram_v2_indices']
seqs = json.loads((HERE / 'generated/fixtures.json').read_text())['sequences']
comparisons = 0
with torch.no_grad():
    for seq in seqs.values():
        for left in [[], [3], [5, 9], [2, 5, 9]]:
            ids = torch.tensor([seq], dtype=torch.int64, device='cpu')
            ctx = torch.tensor([left], dtype=torch.int64, device='cpu') if left else None
            actual = fn(ids, cfg.orders, cfg.heads, cfg.rows, cfg.vocab, ctx, cfg.seed)
            for pos, token in enumerate(seq):
                expected = cfg.indices((left + seq[:pos])[-2:], token)
                for t, row in enumerate(expected):
                    assert actual[t // 4][t % 4][0, pos].item() == row
                    comparisons += 1
        # Split stream with left-context handoff must preserve full-stream hashes.
        whole = fn(torch.tensor([seq], device='cpu'), cfg.orders, 4, cfg.rows, cfg.vocab)
        for start in range(0, len(seq), 17):
            part = seq[start:start + 17]
            ctx = torch.tensor([seq[max(0, start - 2):start]], device='cpu') if start else None
            got = fn(torch.tensor([part], device='cpu'), cfg.orders, 4, cfg.rows, cfg.vocab, ctx)
            for t in range(8):
                assert torch.equal(got[t // 4][t % 4], whole[t // 4][t % 4][:, start:start + len(part)])
                comparisons += len(part)
result = dict(label='HOST CPU hash parity only', device='cpu', torch_version=torch.__version__,
              row_index_comparisons=comparisons, errors=0, checkpoint_loaded=False,
              training_or_scoring=False, prime_rows=cfg.rows)
dump(HERE / 'generated/torch_parity.json', result)
print(json.dumps(result, indent=2))
