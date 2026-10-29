#!/usr/bin/env python3
"""HOST / UNCLEAN: compare git-exported trainers on an unchanged CE replay prefix.

The controller exports pinned git blobs. Workers retain the full 1526-step LR
and QAT schedules and stop after N updates using the existing pause mechanism.
Checkpoint writes are replaced by tensor digests in BOTH workers; this changes
observation/persistence only. Production mode needs external fresh admission
and the canonical GPU lease. CPU fixture mode is not production validation.
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

TRAINER = "experiments/t64_quality/train_t64cs.py"
PINS = {
    "old": ("6813b0d8", "ce6a78679a129d4a14f8fb6a542758561c32daf8d365936ac0b876c01fb34b98"),
    "new": ("1d55152e", "e6fed3148177ea294207731709c812e08c5a56a662f5084928587fab1768b4fe"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def digest(value):
    """Canonical tensor/state digest, including dtype, shape, and dict keys."""
    import torch
    h = hashlib.sha256()

    def visit(v):
        if isinstance(v, torch.Tensor):
            h.update(repr((str(v.dtype), tuple(v.shape))).encode())
            h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=repr):
                h.update(repr(k).encode())
                visit(v[k])
        elif isinstance(v, (tuple, list)):
            h.update(type(v).__name__.encode())
            for item in v:
                visit(item)
        else:
            h.update(repr(v).encode())

    visit(value)
    return h.hexdigest()


def worker(a):
    sys.path.insert(0, str(a.repo))
    if a.device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") not in {
        "GPU-2032d9d2-0a99-8395-db50-f6351549c1e2",
        "GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9",
    }:
        raise RuntimeError("CUDA comparison requires one explicitly admitted Tensor64 4090 UUID")
    import torch
    torch.set_num_threads(a.threads)
    if a.device.startswith("cuda") and a.max_gpu_memory_mib is not None:
        # Optional caller-selected diagnostic limit; there is no recipe VRAM cap.
        # Lead memory direction supersedes the former 21504 MiB default.
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_memory_mib * (1 << 20) / total), 0)
    spec = importlib.util.spec_from_file_location("sco140_exported_" + a.worker, a.out / (a.worker + "_trainer.py"))
    trainer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trainer
    spec.loader.exec_module(trainer)
    trainer.REPO_ROOT = a.repo
    recipe = json.loads((a.repo / "experiments/teacher_transfer_v1/sco140_kd_seed1996_recipe_v1.json").read_text())
    for path, expected in recipe["code_sha256"].items():
        if path == TRAINER:
            continue
        if sha(a.repo / path) != expected:
            raise RuntimeError("Dependency pin changed: " + path)
    if sha(a.data / "tokenizer.json") != recipe["tokenizer"]["sha256"]:
        raise RuntimeError("Tokenizer mismatch")
    replay = a.data / "replays/seed_1996"
    for name, pin in recipe["data"]["replay_arrays_sha256"].items():
        if sha(replay / name) != pin["sha256"]:
            raise RuntimeError("Replay mismatch: " + name)
    if sha(replay / "record_meta.json") != recipe["data"]["replay_record_meta_sha256"]:
        raise RuntimeError("Replay metadata mismatch")
    save = a.out / a.worker
    save.mkdir(exist_ok=False)
    # Frozen CLI retains a positive default persona mix despite replay-only
    # sampling. Prevent an unused synthetic-corpus build; ReplaySampler never
    # opens this placeholder. No persona data enter either run.
    (save / "train_persona.bin").touch()
    pause = a.out / (a.worker + ".pause")
    config = json.loads((a.repo / "experiments/teacher_transfer_v1/lightning16k_ce_control_seed1996_trainer_config_v1.json").read_text())
    argv = list(config["trainer_argv_template"])

    def option(name, value):
        if name in argv:
            argv[argv.index(name) + 1] = str(value)
        else:
            argv.extend([name, str(value)])

    for name, value in {
        "--data-dir": a.data, "--tokenizer": a.data / "tokenizer.json",
        "--window-replay": replay, "--save-dir": save, "--pause-file": pause,
        "--arch-file": a.repo / "experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json",
        "--log-every": 1, "--val-every": 10000, "--ckpt-every": 10000,
        "--ckpt-every-minutes": 0, "--device": a.device,
    }.items():
        option(name, value)
    if a.mode == "cpu-fixture":
        i = argv.index("--arch-file")
        del argv[i:i + 2]
        tiny = {"d_model": 16, "n_heads": 2, "n_kv_heads": 1, "head_dim": 8,
                "n_physical_layers": 1, "loops": 1, "shared_ffn_hidden": 16,
                "num_experts": 2, "expert_ffn_hidden": 8, "top_k": 1,
                "use_moe": False, "use_engram": False}
        option("--arch", json.dumps(tiny))
        option("--compile", "off")
    if a.compile_override is not None:
        option("--compile", a.compile_override)
    write(a.out / (a.worker + "_runtime.json"), {
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": a.device, "compile": argv[argv.index("--compile") + 1],
        "threads": torch.get_num_threads(), "runner_sha256": sha(__file__),
    })
    # Preserve the original training math, optimizer, sampler and schedule.
    # At N only, request the existing checkpoint/pause path and hash payloads.
    original_due = trainer.checkpoint_due

    def checkpoint_due(done, *rest):
        if done == a.updates:
            pause.write_text("bounded equivalence prefix complete\n")
            return True
        return original_due(done, *rest)

    captured = {}

    def observe_save(payload, path, *args, **kwargs):
        if payload["step"] != a.updates:
            raise RuntimeError("Unexpected checkpoint before prefix endpoint")
        for key in ("model_state_dict", "optimizer", "sampler_state", "torch_rng", "python_rng"):
            if key in payload:
                captured[key] = digest(payload[key])
        captured["step"] = payload["step"]
        captured["tokens_seen"] = payload["tokens_seen"]
        write(a.out / (a.worker + "_state_digests.json"), captured)

    trainer.checkpoint_due = checkpoint_due
    trainer.atomic_save = observe_save
    # Capture unrounded per-microbatch CE without replacing its tensor/gradient.
    raw_losses = []
    original_ce = trainer.F.cross_entropy

    def observe_ce(*args, **kwargs):
        result = original_ce(*args, **kwargs)
        raw_losses.append(float(result.detach().cpu()))
        return result

    trainer.F.cross_entropy = observe_ce
    write(a.out / (a.worker + "_argv.json"), [sys.executable, str(spec.origin), *argv])
    sys.argv = [str(spec.origin), *argv]
    trainer.main()
    if (captured.get("step") != a.updates or len(raw_losses) != a.updates * 16
            or not {"model_state_dict", "optimizer", "sampler_state", "torch_rng"} <= captured.keys()):
        raise RuntimeError("Incorrect prefix endpoint or loss count")
    write(a.out / (a.worker + "_raw_losses.json"), raw_losses)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["cpu-fixture", "production"], default="cpu-fixture")
    p.add_argument("--device", default="cpu")
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-gpu-memory-mib", type=int, default=None,
                   help="Optional caller-selected allocator limit; unset by default")
    p.add_argument("--compile-override", choices=["off"], help="Explicit common eager diagnostic; does not validate the frozen compiled runtime")
    p.add_argument("--worker", choices=list(PINS))
    p.add_argument("--prepared", action="store_true", help="Use previously git-exported, hash-verified trainer files")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if not 1 <= a.updates < 305:
        p.error("prefix must end before the frozen QAT onset")
    if a.max_gpu_memory_mib is not None and a.max_gpu_memory_mib <= 0:
        p.error("GPU diagnostic memory cap must be positive when explicitly supplied")
    if dt.datetime.now(dt.timezone.utc) >= dt.datetime(2026, 10, 29, 18, tzinfo=dt.timezone.utc):
        raise RuntimeError("Owner initiation cutoff reached")
    if a.worker:
        worker(a)
        return
    if a.prepared:
        if (a.out / "RESULT.json").exists() or any((a.out / name).exists() for name in PINS):
            raise RuntimeError("Existing result/run; use a fresh output directory")
    else:
        a.out.mkdir(parents=True, exist_ok=False)
    for name, (revision, expected) in PINS.items():
        target = a.out / (name + "_trainer.py")
        if not a.prepared:
            target.write_bytes(subprocess.check_output(["git", "show", revision + ":" + TRAINER], cwd=a.repo))
        if sha(target) != expected:
            raise RuntimeError("Git-exported trainer pin mismatch: " + name)
    if a.prepare_only:
        return
    result = {"evidence": "HOST", "label": "UNCLEAN", "mode": a.mode,
              "max_gpu_memory_mib": a.max_gpu_memory_mib,
              "compile_override": a.compile_override,
              "trainer_pins": PINS, "updates": a.updates, "schedule_steps": 1526,
              "residuals": json.loads((a.repo / "experiments/teacher_transfer_v1/sco140_kd_seed1996_recipe_v1.json").read_text())["residuals"],
              "does_not_show": "No quality, clean-data, lockbox, QAT-phase, EMU/SIM/PHYS or cross-runtime reproducibility claim. CPU fixture is not Arch A/CUDA validation.",
              "observations": "log_every=1; no validation; checkpoint tensors hashed instead of written; existing pause after N; CE .item() per microbatch; unchanged training math and full schedule"}
    for name in PINS:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", name,
               "--repo", str(a.repo), "--data", str(a.data), "--out", str(a.out),
               "--mode", a.mode, "--device", a.device, "--updates", str(a.updates), "--threads", str(a.threads)]
        if a.max_gpu_memory_mib is not None:
            cmd.extend(["--max-gpu-memory-mib", str(a.max_gpu_memory_mib)])
        if a.compile_override is not None:
            cmd.extend(["--compile-override", a.compile_override])
        with (a.out / (name + ".log")).open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = {name: [json.loads(line) for line in (a.out / name / "progress.jsonl").read_text().splitlines()] for name in PINS}
    raw = {name: json.loads((a.out / (name + "_raw_losses.json")).read_text()) for name in PINS}
    states = {name: json.loads((a.out / (name + "_state_digests.json")).read_text()) for name in PINS}
    keys = ["step", "loss", "aux", "lr", "grad_norm", "tokens_seen", "qat", "nonfinite_total"]
    result.update(rows={name: [{k: row[k] for k in keys} for row in value] for name, value in rows.items()},
                  raw_loss_count=len(raw["old"]), max_abs_ce_difference=max(abs(x-y) for x,y in zip(raw["old"], raw["new"])),
                  raw_losses_identical=raw["old"] == raw["new"], state_digests=states,
                  state_digests_identical=states["old"] == states["new"])
    result["pass"] = (result["raw_losses_identical"] and result["state_digests_identical"]
                      and result["rows"]["old"] == result["rows"]["new"]
                      and len(rows["old"]) == len(rows["new"]) == a.updates)
    write(a.out / "RESULT.json", result)
    print(json.dumps(result, indent=2))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
