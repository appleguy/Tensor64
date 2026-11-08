"""Exercise the actual trainer on a bounded G2-B fixture, not a production run."""
import json
import os
import shutil
import subprocess
import sys

import pytest
import torch
import numpy as np

from experiments.g2b_sft_design.source_manifest import read_manifest
from experiments.g2b_sft_design.source_catalog import build_catalog
from experiments.g2b_sft_design.chat_token_store import ChatTokenStore, build_chat_token_store
from experiments.g2b_sft_design.compact_chat_replay import CompactChatReplay
from experiments.g2b_sft_design.test_verified_replay import TOKENIZER, TOKENIZER_SHA, digest, inputs, phase_manifest


@pytest.mark.parametrize("widths", [None, (448, 384)], ids=["baseline", "ffnA"])
def test_trainer_cpu_fixture_resume(tmp_path, widths):
    if not TOKENIZER.exists():
        pytest.skip("provisional tokenizer unavailable")
    assert digest(TOKENIZER.read_bytes()) == TOKENIZER_SHA
    train, dev = inputs(tmp_path, "TRAIN", large_chat=True), inputs(tmp_path, "DEV")
    catalog = tmp_path / "catalog.sqlite"
    catalog_receipt = build_catalog(tmp_path / "TRAIN.json", train["manifest_sha256"],
                                    tmp_path / "DEV.json", dev["manifest_sha256"], catalog)
    store = tmp_path / "chat.sqlite"
    store_receipt = build_chat_token_store(catalog, catalog_receipt["catalog_sha256"],
                                           TOKENIZER, TOKENIZER_SHA, 64, store)
    with ChatTokenStore(store, store_receipt["store_sha256"]) as token_store:
        audit = CompactChatReplay(token_store, seed=7)
        audit.set_phase("stable", np.arange(token_store.count, dtype=np.uint32), train["manifest_sha256"])
        for _ in range(5000):
            audit.draw()
        assert audit.blocks["stable"]["completed"] == [{"labels": 250000, "eos": 5000}]
        audit.require_eos_floor("stable")
    phase_manifest(tmp_path, "decay")
    extra = {"record_id": "decay-extra", "role": "TRAIN", "source_family": "family",
             "text": "Additional synthetic decay text. " * 150}
    payload = (json.dumps(extra) + "\n").encode()
    (tmp_path / "decay-extra.jsonl").write_bytes(payload)
    decay_data = json.loads((tmp_path / "decay.json").read_text())
    decay_chat = [{"record_id": f"decay-chat-{i}", "role": "TRAIN", "source_family": "family",
                   "accepted_for_training": True,
                   "turns": [["user", f"New decay question {i}"], ["assistant", " a" * 49]]}
                  for i in range(20)]
    chat_payload = b"".join((json.dumps(row) + "\n").encode() for row in decay_chat)
    (tmp_path / "decay-chat.jsonl").write_bytes(chat_payload)
    decay_data["sources"] = [source for source in decay_data["sources"] if source["kind"] != "chat"]
    decay_data["sources"].append({"source_id": "decay-chat", "path": "decay-chat.jsonl",
                                   "sha256": digest(chat_payload), "kind": "chat"})
    decay_data["sources"].append({"source_id": "decay-extra-source", "path": "decay-extra.jsonl",
                                  "sha256": digest(payload), "kind": "general"})
    payload = json.dumps(decay_data).encode()
    (tmp_path / "decay.json").write_bytes(payload)
    decay = read_manifest(tmp_path / "decay.json", digest(payload), "TRAIN")
    decay_catalog = tmp_path / "decay-catalog.sqlite"
    decay_catalog_receipt = build_catalog(tmp_path / "decay.json", decay["manifest_sha256"],
                                           tmp_path / "DEV.json", dev["manifest_sha256"], decay_catalog)
    decay_store = tmp_path / "decay-chat.sqlite"
    with ChatTokenStore(store, store_receipt["store_sha256"]) as original:
        decay_store_receipt = build_chat_token_store(decay_catalog, decay_catalog_receipt["catalog_sha256"],
                                                      TOKENIZER, TOKENIZER_SHA, 64, decay_store,
                                                      base_store=original)
    arch = {"d_model": 16, "n_heads": 2, "n_kv_heads": 1, "head_dim": 8,
            "n_physical_layers": 1, "loops": 1, "shared_ffn_hidden": 16,
            "num_experts": 2, "expert_ffn_hidden": 8, "top_k": 1,
            "use_moe": False, "use_engram": False}
    if widths is not None:
        arch.update(shared_ffn_hidden=widths[0], expert_ffn_hidden=widths[1], use_moe=True)
    arch_path = tmp_path / "arch.json"
    arch_path.write_text(json.dumps(arch))
    pause = tmp_path / "PAUSE"
    pause.write_text("pause at first optimizer boundary")
    base = [sys.executable, "-m", "experiments.t64_quality.train_t64cs", "--data-dir", str(tmp_path),
            "--tokenizer", str(TOKENIZER), "--g2b-cpu-fixture-train", str(tmp_path / "TRAIN.json"),
            "--g2b-cpu-fixture-train-sha", train["manifest_sha256"],
            "--g2b-cpu-fixture-dev", str(tmp_path / "DEV.json"),
            "--g2b-cpu-fixture-dev-sha", dev["manifest_sha256"],
            "--g2b-cpu-fixture-tokenizer-sha", TOKENIZER_SHA,
            "--g2b-cpu-fixture-dev-catalog", str(catalog),
            "--g2b-cpu-fixture-dev-catalog-sha", catalog_receipt["catalog_sha256"],
            "--g2b-cpu-fixture-chat-store", str(store),
            "--g2b-cpu-fixture-chat-store-sha", store_receipt["store_sha256"],
            "--device", "cpu", "--no-persona-eval", "--mix", "general=1", "--steps", "4",
            "--batch-size", "4", "--seq-len", "64", "--grad-accum", "1", "--warmup", "1",
            "--arch-file", str(arch_path), "--log-every", "1", "--val-every", "4", "--val-seqs", "2",
            "--ckpt-every", "1", "--qat-start-frac", "1", "--finite-guard", "abort"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def run(directory, extra=()):
        result = subprocess.run([*base, "--save-dir", str(directory), *extra], env=env,
                                capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr

    # Rewarming starts only after a restart and would silently alter the
    # resumed optimizer trajectory even with an otherwise identical command.
    refused = subprocess.run([*base, "--save-dir", str(tmp_path / "rewarm"), "--rewarm-steps", "2"],
                             env=env, capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "without legacy replay, KD, or resume rewarming" in refused.stderr

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run(full)
    run(resumed, ("--pause-file", str(pause)))
    assert json.loads((resumed / "PAUSED").read_text())["step"] == 1
    pause.unlink()
    run(resumed, ("--pause-file", str(pause)))
    a = torch.load(full / "latest.pt", map_location="cpu", weights_only=False)
    b = torch.load(resumed / "latest.pt", map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 4
    assert a["sampler_state"] == b["sampler_state"]
    assert any(a["sampler_state"]["mapped_general"]["exposures"])
    assert any(a["sampler_state"]["stored_chat"]["exposures"])
    assert max(a["sampler_state"]["mapped_general"]["exposures"]) <= 4
    assert all(torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in a["model_state_dict"])
    assert a["nonfinite_total"] == b["nonfinite_total"] == 0
    full_records = [json.loads(line) for line in (full / "progress.jsonl").read_text().splitlines()]
    resumed_records = [json.loads(line) for line in (resumed / "progress.jsonl").read_text().splitlines()]
    assert [r["loss"] for r in full_records] == [r["loss"] for r in resumed_records]
    assert "val_nll_chat" in full_records[-1] and "val_nll_general" in full_records[-1]
    assert all(torch.isfinite(torch.tensor([r["loss"], r["grad_norm"]])).all() for r in full_records)
    print(f"trainer fixture {train['manifest_sha256'][:8]}: losses {[r['loss'] for r in full_records]}, "
          f"grad norms {[r['grad_norm'] for r in full_records]}, three resumed updates bit-identical")

    # A readable replay checkpoint must not silently continue with different
    # optimization or batch semantics, even if the model and sampler load.
    contract_copy = tmp_path / "contract-check"
    shutil.copytree(full, contract_copy)
    catalog_index = base.index("--g2b-cpu-fixture-dev-catalog")
    no_catalog = base[:catalog_index] + base[catalog_index + 4:]
    refused = subprocess.run([*no_catalog, "--save-dir", str(contract_copy)], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "fixture checkpoint update contract differs" in refused.stderr
    for changed in (("--lr", "0.001"), ("--batch-size", "2"), ("--steps", "5")):
        refused = subprocess.run([*base, "--save-dir", str(contract_copy), *changed], env=env,
                                 capture_output=True, text=True, timeout=90)
        assert refused.returncode != 0 and "fixture checkpoint update contract differs" in refused.stderr
    chat_state = torch.load(contract_copy / "latest.pt", map_location="cpu", weights_only=False)
    chat_state["sampler_state"]["stored_chat"]["unique_labels"] += 1
    torch.save(chat_state, contract_copy / "latest.pt")
    refused = subprocess.run([*base, "--save-dir", str(contract_copy)], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "unique labels disagree" in refused.stderr
    shutil.copyfile(full / "latest.pt", contract_copy / "latest.pt")
    missing_contract = torch.load(contract_copy / "latest.pt", map_location="cpu", weights_only=False)
    del missing_contract["g2b_cpu_fixture_update_contract"]
    torch.save(missing_contract, contract_copy / "latest.pt")
    refused = subprocess.run([*base, "--save-dir", str(contract_copy)], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "fixture checkpoint update contract differs" in refused.stderr

    coincident = tmp_path / "coincident"
    coincident_options = ("--g2b-cpu-fixture-branch-step", "1", "--g2b-cpu-fixture-unique-target", "1",
                          "--qat-scale", "q15")
    run(coincident, coincident_options)
    for name in ("g2b_fixture_unique.pt", "g2b_fixture_branch.pt", "latest.pt"):
        checkpoint = torch.load(coincident / name, map_location="cpu", weights_only=False)
        assert checkpoint["step"] == 1
        assert checkpoint["g2b_cpu_fixture_boundaries"]["milestone_saved"]
        assert checkpoint["g2b_cpu_fixture_boundaries"]["branch_saved"]
        assert not checkpoint["qat_enabled"]
    refused = subprocess.run([*base, "--save-dir", str(coincident), *coincident_options], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "fixture branch is held" in refused.stderr
    refused = subprocess.run([*base, "--save-dir", str(coincident), *coincident_options, "--no-resume"],
                             env=env, capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "fixture checkpoints already exist" in refused.stderr
    refused = subprocess.run([*base, "--save-dir", str(coincident), *coincident_options,
                              "--qat-scale", "fp32", "--g2b-cpu-fixture-resume-branch"], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "checkpoint QAT scale differs" in refused.stderr
    # An older or damaged checkpoint missing the hold flag must fail before
    # another optimizer update, even when branch resume was requested.
    checkpoint["g2b_cpu_fixture_boundaries"]["branch_saved"] = False
    torch.save(checkpoint, coincident / "latest.pt")
    refused = subprocess.run([*base, "--save-dir", str(coincident), *coincident_options,
                              "--g2b-cpu-fixture-resume-branch"], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "branch without recording the hold" in refused.stderr

    branch = tmp_path / "branch"
    boundary_options = ("--g2b-cpu-fixture-branch-step", "2", "--g2b-cpu-fixture-unique-target", "1",
                        "--qat-scale", "q15")
    run(branch, boundary_options)
    milestone = torch.load(branch / "g2b_fixture_unique.pt", map_location="cpu", weights_only=False)
    held = torch.load(branch / "g2b_fixture_branch.pt", map_location="cpu", weights_only=False)
    assert milestone["step"] == 1 and milestone["sampler_state"]["ledger"]["unique_chat_labels"] >= 1
    missing_milestone = tmp_path / "missing-milestone"
    missing_milestone.mkdir()
    milestone["g2b_cpu_fixture_boundaries"]["milestone_saved"] = False
    torch.save(milestone, missing_milestone / "latest.pt")
    refused = subprocess.run([*base, "--save-dir", str(missing_milestone), *boundary_options], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "unique milestone without recording it" in refused.stderr
    assert not (missing_milestone / "progress.jsonl").exists()
    premature_branch = tmp_path / "premature-branch"
    premature_branch.mkdir()
    milestone = torch.load(branch / "g2b_fixture_unique.pt", map_location="cpu", weights_only=False)
    milestone["g2b_cpu_fixture_boundaries"]["branch_saved"] = True
    torch.save(milestone, premature_branch / "latest.pt")
    refused = subprocess.run([*base, "--save-dir", str(premature_branch), *boundary_options,
                              "--g2b-cpu-fixture-resume-branch"], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "branch hold before reaching it" in refused.stderr
    assert not (premature_branch / "progress.jsonl").exists()
    premature_unique = tmp_path / "premature-unique"
    premature_unique.mkdir()
    milestone = torch.load(branch / "g2b_fixture_unique.pt", map_location="cpu", weights_only=False)
    milestone["g2b_cpu_fixture_boundaries"]["unique_target"] = 10000
    torch.save(milestone, premature_unique / "latest.pt")
    refused = subprocess.run([*base, "--save-dir", str(premature_unique), *boundary_options,
                              "--g2b-cpu-fixture-unique-target", "10000"], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "unique milestone before reaching it" in refused.stderr
    assert not (premature_unique / "progress.jsonl").exists()
    assert held["step"] == 2 and not held["qat_enabled"] and held["qat_scale"] == "q15"
    assert held["g2b_cpu_fixture_boundaries"]["branch_saved"]
    refused = subprocess.run([*base, "--save-dir", str(branch), *boundary_options], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "fixture branch is held" in refused.stderr
    branch_resumed = tmp_path / "branch-resumed"
    shutil.copytree(branch, branch_resumed)
    refused = subprocess.run([*base, "--save-dir", str(branch), *boundary_options,
                              "--g2b-cpu-fixture-decay", str(tmp_path / "decay.json"),
                              "--g2b-cpu-fixture-decay-sha", decay["manifest_sha256"],
                              "--g2b-cpu-fixture-resume-branch"], env=env,
                             capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "fixture chat record absent from store" in refused.stderr
    decay_options = ("--g2b-cpu-fixture-decay", str(tmp_path / "decay.json"),
                     "--g2b-cpu-fixture-decay-sha", decay["manifest_sha256"],
                     "--g2b-cpu-fixture-decay-chat-store", str(decay_store),
                     "--g2b-cpu-fixture-decay-chat-store-sha", decay_store_receipt["store_sha256"])
    run(branch, (*boundary_options, *decay_options, "--g2b-cpu-fixture-resume-branch"))
    records = [json.loads(line) for line in (branch / "progress.jsonl").read_text().splitlines()]
    assert [r["qat"] for r in records] == [False, False, True, True]
    assert [r["g2b_cpu_fixture"]["phase"] for r in records] == ["stable", "stable", "decay", "decay"]
    final = torch.load(branch / "latest.pt", map_location="cpu", weights_only=False)
    assert final["qat_scale"] == "q15"
    assert final["sampler_state"]["ledger"]["counts"]["stable"] == held["sampler_state"]["ledger"]["counts"]["stable"]
    assert final["sampler_state"]["ledger"]["counts"]["decay"]["chat"] > 0
    assert final["sampler_state"]["mapped_general"]["view_binding"] == decay["manifest_sha256"]
    assert final["sampler_state"]["stored_chat"]["store_history"] == [store_receipt["store_sha256"],
                                                                       decay_store_receipt["store_sha256"]]
    assert any(final["sampler_state"]["stored_chat"]["exposures"][5000:])
    pause.write_text("pause during decay")
    decay_resume_options = (*boundary_options, *decay_options, "--g2b-cpu-fixture-resume-branch",
                            "--pause-file", str(pause))
    run(branch_resumed, decay_resume_options)
    assert json.loads((branch_resumed / "PAUSED").read_text())["step"] == 3
    pause.unlink()
    run(branch_resumed, decay_resume_options)
    resumed_final = torch.load(branch_resumed / "latest.pt", map_location="cpu", weights_only=False)
    assert final["sampler_state"] == resumed_final["sampler_state"]
    assert all(torch.equal(final["model_state_dict"][k], resumed_final["model_state_dict"][k])
               for k in final["model_state_dict"])
