import json
from pathlib import Path
import pytest
from experiments.g2b_sft_design import trajectory as t


def test_bound_and_resume_state():
    rule = json.loads(Path('experiments/g2b_sft_design/trajectory_bound.json').read_text())
    assert t.validate_rule(rule)['reference_runs'] == []
    with pytest.raises(ValueError):
        t.validate_rule(dict(rule, max_1500m_over_500m=1.0))
    state = {}
    t.validate_state(state, 0)
    t.observe(state, t.POSITIONS[0], 1.0)
    t.validate_state(state, t.POSITIONS[0])
    for bad in (float('nan'), float('inf'), 0, 0.971):
        with pytest.raises(ValueError):
            t.observe(state, t.POSITIONS[1], bad)
    t.observe(state, t.POSITIONS[1], 0.97)
    t.validate_state(state, t.POSITIONS[1])
    with pytest.raises(ValueError):
        t.validate_state({}, t.POSITIONS[0])
    with pytest.raises(ValueError):
        t.validate_state({'500000000': 1., '1500000000': .98}, t.POSITIONS[1])
