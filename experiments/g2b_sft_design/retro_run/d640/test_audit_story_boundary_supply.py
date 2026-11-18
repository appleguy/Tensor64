from collections import Counter
from itertools import product

from experiments.g2b_sft_design.retro_run.d640 import audit_story_boundary_supply as m
from experiments.g2b_sft_design.retro_run.d640.test_audit_story_instruction_supply import Tokenizer


def test_augment_reassigns_instead_of_abandoning_a_second_story():
    assert m.allocate([{1, 2}, {1}, {1}], {1: 1, 2: 1}) == {0: 2, 1: 1}


def test_small_allocations_reach_exhaustive_optimum():
    subsets = [set(), {1}, {2}, {1, 2}]
    for options in product(subsets, repeat=3):
        for capacity in ({1: 1, 2: 1}, {1: 0, 2: 2}, {1: 2, 2: 1}):
            actual = m.allocate(options, capacity)
            assert all(v in options[i] for i, v in actual.items())
            assert not Counter(actual.values()) - Counter(capacity)
            feasible = (sum(s != 0 for s in selection)
                        for selection in product(*(s | {0} for s in options))
                        if not Counter(s for s in selection if s) - Counter(capacity))
            assert len(actual) == max(feasible)


def test_alternate_boundary_matches_without_trimming_or_duplicating_story():
    tok = Tokenizer()
    a, b, c = [" ".join([word]*n) for word, n in (("opening", 8), ("turning", 12), ("ending", 26))]
    story = "\n\n".join((a, b, c))
    late = m.shape(tok, m.INSTRUCTION + a + "\n\n" + b, c)
    pool = {late: Counter({"original": 5})}
    rows = [("first", story), ("duplicate", story.upper()), ("single_paragraph", story.replace("\n\n", " "))]
    assert not m.size_openings(tok, rows[:1], pool)["story_matching_upper_bound"]
    result = m.size_boundaries(tok, rows, pool)
    assert result["exact_cardinality_upper_bound"] == 1
    assert result["one_maximum_assignment_by_edition"] == {"first": 1}
    assert result["one_maximum_assignment_geometry"]["labels"] == 27
