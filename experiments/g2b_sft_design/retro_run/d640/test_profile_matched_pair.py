import json
from pathlib import Path

import pytest

from experiments.g2b_sft_design.retro_run.d640 import profile_matched_pair as profile


def test_admission_receipts_and_bead(tmp_path):
    records, receipts, comments = {}, {}, []
    for index, arm in enumerate(('story', 'control'), 1):
        records[arm] = tmp_path / arm
        records[arm].write_text(arm, encoding='utf8')
        stat = records[arm].stat()
        sha = str(index) * 64
        receipts[arm] = tmp_path / (arm + '.receipt')
        receipts[arm].write_text(json.dumps({'path': str(records[arm]), 'sha256': sha,
            'stat': {field: getattr(stat, field) for field in
                     ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')}}), encoding='utf8')
        comments.append({'issue_id': 't-train.48', 'text': sha})
    export = tmp_path / 'comments.json'
    export.write_text(json.dumps(comments), encoding='utf8')
    assert profile.admitted_pair(records, receipts, export)['story'] == '1' * 64
    export.write_text(json.dumps(comments[:1]), encoding='utf8')
    with pytest.raises(ValueError, match='both arm SHAs'):
        profile.admitted_pair(records, receipts, export)
    export.write_text(json.dumps(comments), encoding='utf8')
    records['story'].write_text('changed', encoding='utf8')
    with pytest.raises(ValueError, match='metadata mismatch'):
        profile.admitted_pair(records, receipts, export)


def test_dry_run_command_preserves_shared_recipe(tmp_path):
    config_path = Path(__file__).with_name('matched_story_pair_v2r.json')
    config = json.loads(config_path.read_text(encoding='utf8'))
    command = profile.trainer_command(config, tmp_path / 'records', tmp_path / 'out', 2)
    assert command[command.index('--max-updates') + 1] == '5'
    assert command[command.index('--micro') + 1] == '2'
    assert command[command.index('--eval-batch') + 1] == '1'
    assert command[command.index('--seq-len') + 1] == '512'
    assert '--compile' in command and '--profile' in command
    command = profile.trainer_command(config, Path(config['records']['story']), tmp_path / 'out', 2, 'story', 'a' * 40)
    assert command[command.index('--matched-arm') + 1] == 'story'
    assert command[command.index('--matched-code-commit') + 1] == 'a' * 40
    assert command[command.index('--matched-story') + 1] == config['records']['story']


def test_training_requires_complete_matching_profile(tmp_path):
    from experiments.g2b_sft_design.retro_run.d640.train_matched_pair import (
        validate_profile,
    )

    sha = {'story': '1' * 64, 'control': '2' * 64}
    audit = {'batch': 4, 'story_steps': 511, 'control_steps': 511}
    commit = 'a' * 40
    (tmp_path / 'admission.json').write_text(json.dumps({'sha256': sha, 'micro': 2, 'audit': audit, 'code_commit': commit}))
    for arm in ('story', 'control'):
        (tmp_path / arm).mkdir()
        for path in (tmp_path / arm / 'final.pt', tmp_path / arm / 'profile_top.txt',
                     tmp_path / (arm + '.gpu.csv'), tmp_path / (arm + '.log')):
            path.write_text('ok')
    assert validate_profile(tmp_path, sha, 2, commit) == audit
    with pytest.raises(ValueError, match='microbatch mismatch'):
        validate_profile(tmp_path, sha, 1, commit)
    with pytest.raises(ValueError, match='microbatch mismatch'):
        validate_profile(tmp_path, sha, 2, 'b' * 40)
    (tmp_path / 'control' / 'profile_top.txt').write_text('')
    with pytest.raises(ValueError, match='missing completed profile'):
        validate_profile(tmp_path, sha, 2, commit)
