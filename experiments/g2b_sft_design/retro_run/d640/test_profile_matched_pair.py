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
    assert '--compile' in command and '--profile' in command
