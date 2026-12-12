"""Prove launch selection, command roundtrips and the absence of shell parsing."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from trainer_core.experiment import Benchmark, C2K, L1, plan, worker_args
from trainer_core.l1.train_dual import parse_args


def test_exact_launch_and_numeric_constraints(tmp_path):
    job = L1(tmp_path, "a" * 64, tmp_path / "space in path", 51)
    launch = plan(job)
    assert "torch.distributed.run" in launch["argv"]
    assert launch["argv"][launch["argv"].index("--") + 1] == launch["module"]
    assert str(job.run) in launch["argv"]
    assert launch["slots_per_update"] == 32768 and launch["accumulation"] == 1
    assert plan(replace(job, dry_run=True)) == launch
    for variant in (replace(job, ranks=1), replace(job, global_rows=512), replace(job, refinement=64),
                    replace(job, writer="sync"), replace(job, resume=True, qat="full", qat_start=30)):
        assert parse_args(worker_args(variant)) == variant
        assert plan(variant)["config_sha256"] != launch["config_sha256"]
    assert "torch.distributed.run" not in plan(replace(job, ranks=1))["argv"]
    assert plan(replace(job, global_rows=512))["accumulation"] == 2
    assert plan(replace(job, ranks=1))["accumulation"] == 2
    for bad in (dict(ranks=0), dict(micro=256), dict(global_rows=384), dict(device="cpu"),
                dict(steps=0), dict(trace_steps=-1), dict(refinement=96), dict(qat_start=2),
                dict(manifest_sha256="foo"), dict(backend="ddp", ranks=1)):
        with pytest.raises(ValueError):
            replace(job, **bad)


def test_program_file_and_named_shape_agree(tmp_path):
    pytest.importorskip("tyro")
    from trainer_core.__main__ import parse
    from trainer_core.l1.architecture import R1Architecture
    args = ["l1", "--data", "input", "--manifest-sha256", "a" * 64, "--run", "job", "--steps", "10"]
    f = tmp_path / "model.json"
    desc = R1Architecture(64).document()
    f.write_text(json.dumps(desc))
    config = parse([*args, "--model-json", str(f)])
    assert config == parse([*args, "--refinement", "64"])
    assert config == parse_args(worker_args(config))
    assert plan(config)["architecture_sha256"] == R1Architecture(64).digest
    assert str(f) not in plan(config)["argv"]
    with pytest.raises(ValueError, match="disagree"):
        replace(config, refinement=128)
    desc["visits"][11]["history"] = 6
    f.write_text(json.dumps(desc))
    with pytest.raises(ValueError, match="modified"):
        replace(config)


def test_legacy_worker_defaults():
    common = ["--data", "a", "--manifest-sha256", "b" * 64, "--run", "b", "--steps", "1"]
    original = parse_args(common)
    assert (original.backend, original.writer, original.checkpoint_every) == ("torch", "native", 32)
    assert parse_args([*common, "--sync-checkpoint"]).writer == "sync"


def test_typed_subcommands(tmp_path):
    pytest.importorskip("tyro")
    from trainer_core.__main__ import parse

    common = ["--model", "tiny", "--profile", "cpu", "--mix-json", "train.json"]
    train = parse(["c2k", *common, "--val-bin", "val.bin", "--out-dir", str(tmp_path),
                   "--pin", "dispatch=reference", "engram=reference", "--no-compile"])
    assert isinstance(train, C2K)
    assert worker_args(train).count("--pin") == 2 and "--no-compile" in worker_args(train)
    bench = parse(["benchmark", *common, "--steps", "8", "--warmup-steps", "2",
                   "--baseline-pin", "dispatch=reference"])
    assert isinstance(bench, Benchmark)
    assert "--baseline-pin" in worker_args(bench) and "--ops" not in worker_args(bench)
    assert plan(bench)["module"] == "trainer_core.benchmark"
    assert plan(train)["module"] == "trainer_core.train"
    args = ["l1", "--data", "input", "--manifest-sha256", "a" * 64, "--run",
            str(tmp_path / "never written"), "--steps", "30", "--dry-run"]
    dry = subprocess.run([sys.executable, "-m", "trainer_core", *args], check=True,
                         capture_output=True, text=True, timeout=30)
    assert json.loads(dry.stdout) == {"event": "plan", **plan(parse(args))}
    assert not Path(parse(args).run).exists()



def test_cpu_entry_point_runs_train_and_benchmark(tmp_path):
    pytest.importorskip("tyro")
    from ._tiny import write_mix

    mix = write_mix(tmp_path / "input")
    common = ["--model", "tiny", "--profile", "cpu", "--mix-json", str(mix),
              "--no-compile", "--steps", "2"]
    training = C2K("tiny", "cpu", mix, mix.parent / "s0.bin", tmp_path / "learn",
                   no_compile=True, steps=2, val_tokens=128)
    train = subprocess.run([sys.executable, "-m", "trainer_core", "c2k", *worker_args(training)],
                           capture_output=True, text=True, timeout=45)
    assert train.returncode == 0, train.stderr[-500:]
    assert (training.out_dir / "latest.pt").exists()
    bench = subprocess.run([sys.executable, "-m", "trainer_core", "benchmark", *common,
                            "--ops", "attention", "--out-dir", str(tmp_path / "benchmark")],
                           capture_output=True, text=True, timeout=45)
    assert bench.returncode == 0, bench.stderr[-500:]
    winner, = (tmp_path / "benchmark").glob("*.winners.json")
    assert json.loads(winner.read_bytes())["ops"]["attention"]["steps"] == 2

