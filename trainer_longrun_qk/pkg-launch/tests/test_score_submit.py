import subprocess
from unittest.mock import Mock, patch

import pytest

from training.score_submit import dispatch, reserve


ROW = ("show", "1" * 32, ["--set", "show"])


def tracking_client():
    client = Mock()
    client.get_run.return_value.data.tags = {}
    return client


def test_release_only_after_checker_and_tags(tmp_path):
    client = tracking_client()
    # The current view reuses the submitter but has a newer training.score_log.
    module = tmp_path / "current" / "training" / "score_submit.py"
    module.parent.mkdir(parents=True)
    module.symlink_to(tmp_path / "old" / "training" / "score_submit.py")
    with (patch("training.score_submit.__file__", str(module)),
          patch("training.score_submit.job_id", side_effect=["200", "201"]) as submit,
          patch("training.score_submit.subprocess.run") as control):
        result = dispatch(client, [ROW], 1800000000, command=["eval.sh"], checker="check.sh",
                          partition="score")
    assert "--hold" in submit.call_args_list[0].args[0]
    assert "--dependency=afterany:200" in submit.call_args_list[1].args[0]
    assert submit.call_args_list[1].args[1]["T64_PKG"] == str(tmp_path / "current")
    client.set_tag.assert_any_call(ROW[1], "tensor64.score.show.check_job_id", "201")
    control.assert_called_once_with(["scontrol", "release", "200"], check=True)
    assert result["checks"][ROW[1]] == "201"


def test_failed_checker_submission_retains_hold():
    with (patch("training.score_submit.job_id",
                side_effect=["200", subprocess.CalledProcessError(1, "sbatch")]),
          patch("training.score_submit.subprocess.run") as control,
          pytest.raises(subprocess.CalledProcessError)):
        dispatch(tracking_client(), [ROW], 1800000000, command=["eval.sh"],
                 checker="check.sh", partition="score")
    control.assert_not_called()


def test_off_slurm_deadline_and_no_scheduler():
    client = tracking_client()
    with patch("training.score_submit.job_id") as submit:
        assert dispatch(client, [ROW], 1800000000) == {"runs": [ROW[1]]}
    submit.assert_not_called()
    client.set_tag.assert_any_call(ROW[1], "tensor64.score.show.check_by_unix", "1800000000")


def test_bound_work_cannot_be_submitted_twice():
    client = tracking_client()
    client.get_run.return_value.data.tags = {"tensor64.score.show.check_by_unix": "1800000000"}
    with (patch("training.score_submit.job_id") as submit,
          pytest.raises(ValueError, match="already bound")):
        dispatch(client, [ROW], 1800000000)
    submit.assert_not_called()


def test_plan_validated_before_begin():
    item = dict(set="show", work_id="m:show", model="m", export_sha="a" * 64,
                artifacts=["long.json"])
    with patch("training.score_submit.subprocess.check_output") as score:
        with pytest.raises(ValueError):
            reserve([item, item])
        score.assert_not_called()
        score.return_value = ROW[1] + "\n"
        assert reserve([item])[0][1] == ROW[1]
    assert "--begin" in score.call_args.args[0]


def test_training_receipt_reserves_a_checker_per_score_set():
    rid = ROW[1]
    item = dict(set="arc", work_id="m:arc", model="m", export_sha="a" * 64,
                training_run_id=rid, artifacts=["full.json"])
    with patch("training.score_submit.subprocess.check_output", return_value=rid) as score:
        with pytest.raises(ValueError):
            reserve([item, dict(item, work_id="other")])
        with pytest.raises(ValueError):
            reserve([item, dict(item, training_run_id=None, work_id="other")])
        score.assert_not_called()
        reservations = reserve([item, dict(item, set="answers", work_id="m:answers")])
    client = tracking_client()
    run = client.get_run.return_value
    run.info.status, run.info.lifecycle_stage = "FINISHED", "active"
    run.data.tags.update({"tensor64.receipt_export_sha256": item["export_sha"], "tensor64.receipt_step": "17"})
    for name in ("arc", "answers"):
        run.data.tags[f"tensor64.score.{name}.status"] = "pending"
        run.data.tags[f"tensor64.score.{name}.export_sha256"] = item["export_sha"]
    with (patch("training.score_submit.job_id", side_effect=["200", "201", "202"]) as submit,
          patch("training.score_submit.subprocess.run") as control):
        result = dispatch(client, reservations, 2000000000, command=["eval.sh"], checker="check.sh",
                          partition="score")
    assert result["checks"] == {rid + ":arc": "201", rid + ":answers": "202"}
    for call in submit.call_args_list[1:]:
        cmd = call.args[0]
        assert "--dependency=afterany:200" in cmd
        assert cmd[cmd.index("--training-run-id") + 1] == rid
    control.assert_called_once_with(["scontrol", "release", "200"], check=True)
    run.data.tags["tensor64.score.arc.status"] = "complete"
    with patch("training.score_submit.job_id") as submit, pytest.raises(ValueError, match="already bound"):
        dispatch(client, reservations, 2000000000)
    submit.assert_not_called()
