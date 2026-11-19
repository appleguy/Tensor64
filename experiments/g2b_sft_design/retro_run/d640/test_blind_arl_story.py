import random

import pytest

from experiments.g2b_sft_design.retro_run.d640.blind_arl_story import ARMS, blind


def fixture():
    tapes = {arm: [{'id': f'original-{i}', 'opening': f'opening-{i}', 'text': f'{arm} response {i}'}
                   for i in range(60)] for arm in ARMS}
    return tapes, {arm: 'a' * 64 for arm in ARMS}


def test_item_permutation_is_reversible_without_private_leak():
    tapes, shas = fixture()
    ids = iter(f'anon-{i}' for i in range(60))
    packet, key = blind(tapes, shas, random.Random(19), lambda: next(ids))
    assert len(packet) == len(key['items']) == 60
    assert all(set(row) == {'id', 'opening', 'responses', 'criteria'} for row in packet)
    assert all('original-' not in str(row) for row in packet)
    for i, (row, assignment) in enumerate(zip(packet, key['items'])):
        assert set(assignment['order']) == set(ARMS)
        assert [row['responses'][side] for side in 'ABC'] == [tapes[arm][i]['text'] for arm in assignment['order']]


def test_rejects_mismatched_prompt_or_panel():
    tapes, shas = fixture()
    tapes['story'][1]['opening'] = 'changed'
    with pytest.raises(ValueError, match='opening'):
        blind(tapes, shas, random.Random(0), lambda: 'same')
    tapes, shas = fixture()
    tapes['control'].pop()
    with pytest.raises(ValueError, match='IDs or order'):
        blind(tapes, shas, random.Random(0), lambda: 'unused')


def test_score_requires_complete_independent_boolean_ratings():
    from experiments.g2b_sft_design.retro_run.d640.score_blind_arl import score
    tapes, shas = fixture()
    ids = iter(f'anon-{i}' for i in range(60))
    _, assignment = blind(tapes, shas, random.Random(19), lambda: next(ids))
    ratings = []
    for item in assignment['items']:
        r = {'id': item['id']}
        for side, arm in zip('ABC', item['order']):
            r[side] = {'continuity': True, 'causal_progression': True, 'complete_ending': arm == 'story'}
        ratings.append(r)
    result = score(assignment, ratings)
    assert result['arm_pass_counts']['story']['joint'] == 60
    assert result['arm_pass_counts']['control']['complete_ending'] == 0
    assert result['story_paired_vs']['parent']['joint_win'] == 60
    inference = result['paired_inference']['parent']['joint']
    assert inference['delta_pass_fraction'] == 1.0
    assert inference['ci95_hoeffding'][0] < 1.0
    assert inference['exact_discordant_two_sided_p'] == 2 / 2 ** 60
    assert result['paired_inference']['parent']['coherence']['exact_discordant_two_sided_p'] == 1
    ratings[0]['A']['continuity'] = 1
    with pytest.raises(ValueError, match='Booleans'):
        score(assignment, ratings)


def test_stop_diagnostics_join_only_after_blinded_ratings():
    from experiments.g2b_sft_design.retro_run.d640.score_blind_arl import (
        stop_diagnostics,
    )
    tapes, shas = fixture()
    ids = iter(f'anon-{i}' for i in range(60))
    _, assignment = blind(tapes, shas, random.Random(19), lambda: next(ids))
    ratings = []
    for item in assignment['items']:
        row = {'id': item['id']}
        for side, arm in zip('ABC', item['order']):
            row[side] = {'continuity': True, 'causal_progression': True, 'complete_ending': arm == 'story'}
        ratings.append(row)
    for arm in ARMS:
        for row in tapes[arm]:
            row.update(stop='eos', tokens=12)
    result = stop_diagnostics(assignment, ratings, tapes)
    assert result['story']['stop_counts']['eos_complete'] == 60
    assert result['control']['stop_counts']['eos_incomplete'] == 60
    tapes['story'][0]['id'] = 'wrong'
    with pytest.raises(ValueError, match='tape IDs'):
        stop_diagnostics(assignment, ratings, tapes)
