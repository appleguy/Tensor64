"""Small ML sampler API check before resuming the fixed evaluation."""
import json
import torch
from g2a_generate_v5 import sample_cdf, nucleus_mask

cdf = torch.tensor([0.125, 0.5, 1.0])
cases = [(0.0, 0), (0.125, 0), (0.25, 1), (0.5, 1), (0.75, 2), (1.0, 2)]
for u, expected in cases:
    assert sample_cdf(cdf, u) == expected
gen = torch.Generator().manual_seed(868)
logits = torch.tensor([3., 1., 0., -1.])
logits[~nucleus_mask(logits, 0.9)] = float('-inf')
probs = torch.softmax(logits, dim=-1)
cdf = torch.cumsum(probs, dim=-1)
draws = []
for _ in range(100):
    u = torch.rand((), generator=gen).item()
    expected = next((i for i, p in enumerate(cdf.tolist()) if p >= u), len(cdf)-1)
    got = sample_cdf(cdf, u)
    assert got == expected
    draws.append(got)
print(json.dumps({'passed': True, 'boundary_cases':len(cases), 'seeded_draws':len(draws), 'torch':torch.__version__}))
