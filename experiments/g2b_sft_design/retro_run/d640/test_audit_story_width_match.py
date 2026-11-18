from experiments.g2b_sft_design.retro_run.d640.audit_story_width_match import assign, layout, measure, witness


def test_width_and_eligibility_matter_and_no_control_reuse():
    rows = [('a', 'x', [(50, 250)]), ('b', 'y', [(54, 246), (51, 255)])]
    capacity = {(52, 248): 1, (50, 256): 1, (50, 252): 10}
    assert not assign(rows, capacity, 0)
    pairs = assign(rows, capacity, 4)
    assert len(pairs) == 2
    assert all(sum(s) == sum(c) for _, _, s, c in pairs)
    assert len({c for _, _, _, c in pairs}) == 2
    report = measure(rows, capacity)["all"]
    assert report["single_pass_label_ceiling_over_intact_works"] == 507


def test_synchronized_counts_are_not_synchronized_masks():
    pairs = [(str(i), 'a', (110, 190), (98, 202)) for i in range(10)]
    result = witness(pairs)
    assert result["synchronized_windows"]
    assert result["windows"] == 6 and result["aligned_eos"] == 10
    assert result["mask_position_disagreements"] == 120
    assert result["supervised_story"] == 1910 and result["supervised_control"] == 2030
    for epochs in result["before_validation_split_shuffle_only"].values():
        for epoch in epochs:
            assert epoch["batches"] == 1
            assert epoch["max_abs_batch_label_gap"] == epoch["control_labels"] - epoch["story_labels"]
    assert sum(seg.count(2) for _, seg in layout((p[2] for p in pairs))) == 10


def test_equal_aggregate_can_still_change_packed_batch_exposure():
    pairs = [(str(i), 'a', (110, 190), (98, 202) if i < 5 else (122, 178)) for i in range(10)]
    result = witness(pairs)
    assert result["supervised_story"] == result["supervised_control"]
    assert result["aligned_eos"] == 10
    assert any(e["story_labels"] != e["control_labels"]
               for v in result["before_validation_split_shuffle_only"].values() for e in v)
