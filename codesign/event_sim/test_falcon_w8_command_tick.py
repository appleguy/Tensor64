import pytest

from codesign.event_sim.falcon_w8_command_tick import commands
from codesign.event_sim.falcon_w8_source_tick import LBA

REQUESTS = [(0, 512, 513), (1, 44, 8)]
SPLIT = ["C 1 1 0 512 1", "C 2 1 0 1 0", "T 2 2 512 1",
         "C 0 1 44 8 0", "T 1 1 0 8"]


def test_preserves_command_and_original_read_order():
    assert list(commands(SPLIT, REQUESTS)) == [
        (0, 0, LBA + 1, 1, 0, 512, 1), (0, 0, LBA + 2, 1, 0, 1, 0),
        (1, 1, LBA, 1, 44, 8, 0),
    ]


@pytest.mark.parametrize("lines", [
    SPLIT[:-1],
    SPLIT + ["T 0 0 0 0"],
    [SPLIT[1], *SPLIT[1:]],
    [*SPLIT[:2], "T 2 2 513 0", *SPLIT[3:]],
    [*SPLIT[:3], "C 0 1 44 8 1", SPLIT[-1]],
])
def test_rejects_shifted_torn_or_impossible_output(lines):
    with pytest.raises(ValueError):
        list(commands(lines, REQUESTS))
