"""Checks fixed-prior dispatch without access to project route files."""
from types import SimpleNamespace
from unittest.mock import patch
from codesign.event_sim import v6_packed_replay as p


class Fixed:
    def __init__(self):
        self.programs=SimpleNamespace(order=[(layer,2*key) for layer in range(12) for key in range(24)])
    def causal(self, seq):
        for _ in seq[1:]:
            yield [tuple((key,page) for page in range(4) for key in range(24)) for _ in range(12)]


def test_supplied_predictor_does_not_fit_on_scored_prompts():
    step=SimpleNamespace(layers=tuple((0,1,2,3) for _ in range(12)))
    prompts=[[step,step],[step,step]]
    with patch.object(p.leases,'fit',side_effect=AssertionError('scored data fitted')):
        tape=p.selection(prompts,{},62,predictor=Fixed())
    assert tape['pins_by_fold'][0]==tape['pins_by_fold'][1]
    assert tape['rows'][0][2]==tape['rows'][1][2]
    assert all(len(layer[3])==8 for row in tape['rows'] for layer in row[2])
    assert all(all(a[4]==layer[2]+8 for a in arrivals)
               for row,position in zip(tape['rows'],tape['early_landing'],strict=True)
               for layer,arrivals in zip(row[2],position,strict=True))
