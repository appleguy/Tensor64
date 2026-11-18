import struct

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from experiments.g2b_sft_design.posttrain import preflight_lfm3_fullhead_input as p


def test_render_generation_block_without_dropping_text():
    env = ImmutableSandboxedEnvironment(extensions=[p.GenerationBlock])
    assert env.from_string("a{% generation %} b {{ answer }}{% endgeneration %} c").render(
        answer="d") == "a b d c"


def test_tape_exact_little_endian():
    assert p.tape([0, 999], 1000) == struct.pack("<ii", 0, 999)


@pytest.mark.parametrize("ids", [[0], [0, True], [0, 1000], [0, -1], [0] * 257])
def test_reject_unbounded_or_wrong_domain(ids):
    with pytest.raises(ValueError):
        p.tape(ids, 1000)
