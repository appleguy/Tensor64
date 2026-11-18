import pytest

from experiments.g2b_sft_design.posttrain.audit_lfm3_sft_cache import label_regions
from experiments.g2b_sft_design.posttrain.build_records import TEACHER_PROVENANCE
from experiments.g2b_sft_design.templates import ASSISTANT, EOS, IGNORE, THINK_END, THINK_START, USER


def test_regions_distinguish_delimiters_and_ignore_capped_terminal():
    x = [USER, 20, ASSISTANT, THINK_START, 30, THINK_END, 31]
    y = [IGNORE, IGNORE, THINK_START, 30, THINK_END, 31, IGNORE]
    assert label_regions(x, y) == {2: 'delimiters', 3: 'think', 4: 'delimiters', 5: 'answer'}
    y[-1] = EOS
    assert label_regions(x, y)[6] == 'terminal'
    y[4] = EOS
    with pytest.raises(ValueError, match='unexpected supervised'):
        label_regions(x, y)


def test_explicit_family_avoids_mislabeled_lfm3_records():
    assert TEACHER_PROVENANCE['lfm3'] == ('lfm3', 'lfm3_teacher')
    assert TEACHER_PROVENANCE['nemotron'] == ('nemo', 'nemotron_teacher')
