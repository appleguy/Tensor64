"""Invented, short S1 packs. No tokenizer assets, dataset indexes or checkpoints needed."""
import json
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from n1data import matched
from training import longrun
from training.identity import atomic_json, check_arm, check_data, run_id_of, sha256_file


def pack(root, start=0, rows=128, prefix=None):
    root.mkdir()
    ptr = np.arange(0, 2 * rows + 1, 2, dtype="<u4")
    members = np.zeros((2 * rows, 3), dtype="<u4")
    members[:, 0] = np.arange(2 * start, 2 * (start + rows))
    members[:, 2] = 7
    np.save(root / "row_ptr.npy", ptr)
    np.save(root / "members.npy", members)
    for key, v in matched.VOCABS.items():
        ids = np.zeros((rows, 512), dtype="<u2")
        first = [18, 2057] if key == "klm4k" else [v.size - 1]
        tokens = [*first, v.eos, 19, 9, v.eos]
        ids[:, :len(tokens)] = tokens
        ids[:, 0] -= np.arange(start, start + rows, dtype="<u2") // 64
        np.save(root / f"{key}.ids.npy", ids)
        np.save(root / f"{key}.lengths.npy", np.tile(np.array([len(first) + 1, 3], "<u2"), rows))
    meta = dict(format=matched.PACKING, rows=rows, start_row=start, source_sha256="a"*64,
                stream_sha256=("b" if start else "c")*64, prefix_sha256=prefix,
                tokenizers={k: v.sha256 for k, v in matched.VOCABS.items()},
                files={f.name: sha256_file(f) for f in root.glob("*.npy")})
    atomic_json(root / "manifest.json", meta)
    return dict(path=str(root), manifest_sha256=sha256_file(root / "manifest.json"))


def arm(root, spec, key="klm4k"):
    recipe = dict(parent_step=None, looks=[1], stop=1, checkpoint_every=1, micro_rows=32,
                  env=dict(T64_CONTEXT=512, T64_DENSE_ARCH="s1", T64_ENGRAM_O3_BITS=15),
                  matched=dict(spec, tokenizer=key))
    root.mkdir()
    atomic_json(root / "next.json", recipe)
    longrun.prepare(longrun.PACKAGE / "inputs/ctrl", root / "next.json", root)
    return check_arm(root / "arm")


def test_profile_preparation(tmp_path):
    from experiments.matched_profile import prepare_profiles
    from training.fit import parser

    base = tmp_path / "s1"
    recipe = base / "next.json"
    atomic_json(recipe, dict(parent_step=None, looks=[2048], stop=2048,
                env=dict(T64_DENSE_ARCH="s1", T64_ENGRAM_O3_BITS=15, T64_CONTEXT=512)))
    longrun.prepare(longrun.PACKAGE / "inputs/ctrl", recipe, base)
    root = tmp_path / "probe"
    prepare_profiles(base / "arm", root)
    for key in matched.VOCABS:
        args = parser().parse_args(["--world", "1", "--arm-dir", str(root / key / "arm"),
                                    "--data", str(root / "synthetic"), "--output", str(root / key / "run"),
                                    "--l1", str(longrun.L1), "--stop-after", "32"])
        resolved = check_arm(args.arm_dir)["resolved"]
        assert resolved["looks"] == [args.stop_after] and resolved["data"]["micro_rows"] == 16
        rows = matched.MatchedRows(args.data, key, 2048)
        assert rows[30*64:31*64][:, 4].sum() == 64 * 510
    assert "T64_VOCAB_SIZE" not in check_arm(base / "arm")["resolved"]["env"]


def test_one_schedule_two_maps(tmp_path):
    source = tmp_path / "source"
    spec = pack(source)
    k = arm(tmp_path / "k", spec)
    p = arm(tmp_path / "p", spec, "pyra16k")
    assert k["run_id"] != p["run_id"] and k["binding_sha"] != p["binding_sha"]
    for item, key in ((k, "klm4k"), (p, "pyra16k")):
        resolved = item["resolved"]
        v = matched.vocabulary(resolved)
        assert resolved["data_sha"] == spec["manifest_sha256"] and v == matched.VOCABS[key]
        facts = check_data(source, resolved)
        assert facts["rows"] == 128 and len(facts["files"]) == 6
        batches = matched.MatchedRows(source, key, facts["rows"])
        x, y, seg, pos, mask = batches[:1][0]
        start = 3 if key == "klm4k" else 2
        assert y[start-2] == v.eos and y[start + 1] == v.eos
        assert x[start-1] == v.eos and y[start-1] == v.pad
        assert seg[start-1:start+4].tolist() == [-1, 1, 1, -1, -1]
        assert pos[start-1:start+4].tolist() == [0, 0, 1, 0, 0]
        assert mask[start-1:start+4].tolist() == [0, 1, 1, 0, 0]
        assert not mask[start+2:].any() and mask.sum() == start + 1
        assert batches[63:65].shape == (2, 5, 512)
        assert (batches[63:65][:, 0, 0].astype(int) == [int(x[0]), int(x[0])-1]).all()
    with pytest.raises(ValueError, match="model and matched"):
        check_data(source, {**k["resolved"], "env": p["resolved"]["env"]})
    with pytest.raises(ValueError, match="full hashes"):
        check_data(source, k["resolved"], full_hash=False)
    with pytest.raises(ValueError, match="matched data"):
        matched.vocabulary(dict(data={}, env=p["resolved"]["env"]))
    np.save(source / "members.npy", np.zeros((256, 3), dtype="<u4"))
    with pytest.raises(ValueError, match="members.npy"):
        check_data(source, k["resolved"])


def test_joined_context_is_a_distinct_ce_recipe(tmp_path):
    spec = pack(tmp_path / "source")
    base = arm(tmp_path / "base", spec)["resolved"]
    joined = arm(tmp_path / "joined", dict(spec, join_contiguous=True))["resolved"]
    assert joined["run_id"] != base["run_id"]
    assert check_data(tmp_path / "source", joined) == check_data(tmp_path / "source", base)
    with pytest.raises(ValueError, match="Joined context"):
        check_data(tmp_path / "source", dict(joined, variant="klm-kd", distillation={"pilot": True}))
    assert joined["data"].pop("join_contiguous") is True
    assert run_id_of(joined) == base["run_id"]


def test_join_only_touching_members_preserves_ordered_targets(tmp_path):
    # The two rows touch each other at byte 9. Reset there, at the one-byte
    # gap and at the change of document even though its offsets touch.
    np.save(tmp_path / "row_ptr.npy", np.array([0, 1, 4, 8], "<u4"))
    np.save(tmp_path / "members.npy", np.array([
        [1, 0, 2], [2, 0, 3], [2, 3, 6], [2, 6, 9],
        [2, 9, 12], [2, 13, 16], [3, 16, 19], [3, 19, 22]], "<u4"))
    ids = np.zeros((3, 512), dtype="<u2")
    ids[0, :2] = [8, 2]
    ids[1, :8] = [11, 12, 2, 13, 2, 14, 15, 2]
    ids[2, :9] = [16, 2, 17, 18, 2, 19, 2, 20, 2]
    np.save(tmp_path / "klm4k.ids.npy", ids)
    np.save(tmp_path / "klm4k.lengths.npy", np.array([2, 3, 2, 3, 2, 3, 2, 2], "<u2"))
    plain = matched.MatchedRows(tmp_path, "klm4k", 3)[1:]
    rows = matched.MatchedRows(tmp_path, "klm4k", 3, join_contiguous=True)
    joined = rows[1:]
    for before, after in zip(plain, joined):
        np.testing.assert_array_equal(before[:2, before[4] == 1], after[:2, after[4] == 1])
    assert joined[0, :, :7].tolist() == [
        [11, 12, 13, 14, 15, 2, 0], [12, 2, 2, 15, 2, 0, 0],
        [0, 0, 0, 0, 0, -1, -1], [0, 1, 2, 3, 4, 0, 0], [1, 1, 1, 1, 1, 0, 0]]
    assert joined[1, 2, :9].tolist() == [0, -1, 1, 1, -1, 2, 2, -1, -1]
    assert joined[1, 3, :9].tolist() == [0, 0, 0, 1, 0, 0, 1, 0, 0]
    np.testing.assert_array_equal(joined[1:], rows[2:])


def test_boundary_validation_and_full_width(tmp_path):
    source = tmp_path / "source"
    pack(source)
    ids = np.load(source / "klm4k.ids.npy", mmap_mode="r+")
    lens = np.load(source / "klm4k.lengths.npy", mmap_mode="r+")
    ids[0, :] = 17
    ids[0, [2, 511]] = 2
    lens[1] = 509
    for row, col, bad in ((1, 0, 0), (2, 1, 1), (3, 2, 8), (4, 7, 42), (5, 0, 4100), (6, 1, 2)):
        ids[row, col] = bad
    lens[14] = 1
    lens[16] = 511
    batches = matched.MatchedRows(source, "klm4k", len(ids))
    x, y, seg, pos, mask = batches[0:1][0]
    assert (x[-1], y[-2], seg[-1], pos[-2], mask.sum()) == (2, 2, -1, 507, 510)
    spans = np.load(source / "members.npy", mmap_mode="r+")
    spans[1] = [0, 7, 20]
    joined = matched.MatchedRows(source, "klm4k", len(ids), join_contiguous=True)
    x, y, seg, pos, mask = joined[:1][0]
    assert (x[-2], x[-1], y[-3], y[1], seg[-3], pos[-3], mask.sum()) == (2, 0, 2, 2, 0, 509, 510)
    for i in range(1, 9):
        with pytest.raises(ValueError, match="Matched (token|member)"):
            batches[i:i+1]
        with pytest.raises(ValueError, match="Matched (token|member)"):
            joined[i:i+1]


def test_no_relabel_or_cursor_change(tmp_path):
    spec = pack(tmp_path / "prefix")
    parent = arm(tmp_path / "arm", spec)["resolved"]
    suffix = pack(tmp_path / "tail", start=128, rows=64, prefix=spec["manifest_sha256"])
    parent["looks"] = [1, 3]
    for change in (dict(tokenizer="pyra16k"), dict(manifest_sha256="e"*64), dict(join_contiguous=True), {}):
        with pytest.raises(ValueError):
            matched.bind(parent, {**suffix, "tokenizer": "klm4k", **change}, 1 if change else 2)
    with pytest.raises(ValueError, match="requires its pinned parent"):
        matched.bind(parent, dict(suffix, tokenizer="klm4k"))
    spans = np.load(tmp_path / "tail" / "members.npy", mmap_mode="r+")
    spans[0] = [255, 6, 8]  # The last prefix member ends at byte 7.
    with pytest.raises(ValueError, match="repeats a source span"):
        matched.MatchedRows(suffix["path"], "klm4k", 192, dict(path=spec["path"], rows=128))


def test_replay_preserves_boundary_then_revisits_only_trained_rows(tmp_path):
    spec = pack(tmp_path / "prefix", rows=192)
    parent = arm(tmp_path / "arm", spec)["resolved"]
    spec.update(tokenizer="klm4k", repeat_once=True)
    parent["looks"] = [2, 4]
    for wrong in (dict(tokenizer="pyra16k"), dict(join_contiguous=True), dict(repeat_once=1)):
        with pytest.raises(ValueError, match="Replay"):
            matched.bind(parent, {**spec, **wrong}, 2)
    for parent_step in (None, 1, 3):
        with pytest.raises(ValueError, match="Replay"):
            matched.bind(parent, spec, parent_step)
    parent["looks"] = [2, 5]
    with pytest.raises(ValueError, match="Replay"):
        matched.bind(parent, spec, 2)
    parent["looks"] = [2, 4]
    matched.bind(parent, spec, 2)
    parent["lineage"] = dict(parent_step=2)
    folder = tmp_path / "prefix"
    facts = check_data(folder, parent)
    base = matched.MatchedRows(folder, "klm4k", facts["rows"])
    replay = matched.MatchedRows(folder, "klm4k", facts["rows"], repeat_rows=parent["data"]["repeat_rows"])
    assert len(base) == 192 and len(replay) == 320
    np.testing.assert_array_equal(replay[128:192], base[128:192])
    np.testing.assert_array_equal(replay[192:256], base[:64])
    np.testing.assert_array_equal(replay[256:320], base[64:128])
    np.testing.assert_array_equal(replay[175:201], np.concatenate((base[175:], base[:9])))
    assert not len(replay[320:])
    parent["data"]["repeat_rows"] = 192
    with pytest.raises(ValueError, match="Replay"):
        check_data(folder, parent)


def test_prepare_health_then_append_at_real_ordinals(tmp_path):
    """Exercise recipe and receipt resolution at full scale with manifests only."""
    from training.fit import learning_schedule
    from training import progress_review

    def geometry(folder, cursor, count, prior=None):
        # Only prepare() reads these synthetic manifests. No full-size arrays.
        spec = pack(folder, rows=64)
        path = folder / "manifest.json"
        record = json.loads(path.read_bytes())
        record.update(rows=count, start_row=cursor, prefix_sha256=prior)
        atomic_json(path, record)
        return dict(spec, tokenizer="klm4k", manifest_sha256=sha256_file(path))

    # Use an invented WSD base. Neither matched arm should need a schedule edit.
    seed = tmp_path / "seed"
    atomic_json(seed / "next.json", dict(looks=[8192], stop=8192, parent_step=None, updates=490000,
                env=dict(T64_CONTEXT=512, T64_DENSE_ARCH="s1", T64_ENGRAM_O3_BITS=15)))
    longrun.prepare(longrun.PACKAGE / "inputs/ctrl", seed / "next.json", seed)
    base = seed / "arm"
    template = check_arm(base)["resolved"]
    template["optimizer"].update(schedule="wsd", lr_final=0.)
    template["run_id"] = run_id_of(template)
    atomic_json(base / "resolved.json", template)
    parent = tmp_path / "s1"
    checkpoint = parent / "run/train8192"
    trained, reserved = 8192 * 64, 64
    first = dict(looks=[8192], stop=8192, parent_step=None, micro_rows=32, env={})
    first["matched"] = geometry(tmp_path / "short", 0, trained)
    with pytest.raises(ValueError, match="one untrained"):
        longrun.Recipe(**first).resolve(base)
    first["matched"] = geometry(tmp_path / "prefix", 0, trained + reserved)
    atomic_json(parent / "next.json", first)
    longrun.prepare(base, parent / "next.json", parent)
    identity = check_arm(parent / "arm")
    resolved = identity["resolved"]
    assert resolved["updates"] == 490000 and resolved["data"]["micro_rows"] == 32
    assert resolved["optimizer"] == template["optimizer"]
    ckpt = checkpoint / longrun.checkpoint(8192)
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"invented checkpoint")
    export = checkpoint / "fake-export"
    export.write_bytes(b"invented export")
    atomic_json(checkpoint / "receipt.json", dict(step=8192, status="partial", progress=[trained, 8192],
                lightning_ckpt=str(ckpt), export=str(export), export_sha256=sha256_file(export),
                run_id=identity["run_id"], resolved_sha=identity["resolved_sha"]))
    plan = dict(control_export_sha256=sha256_file(export), panel_id="fixture", scorer_id="fixture",
                hypothesis="fixture", primary="fixture", question="fixture", max_steps=32768, max_gpu_hours=6)
    second = dict(looks=[8192, 32768], stop=32768, parent_step=8192,
                  parent_stage=str(checkpoint), env={}, review=plan)
    second["matched"] = geometry(tmp_path / "suffix", trained + reserved,
                                  32768 * 64 - trained - reserved, resolved["data_sha"])
    child = tmp_path / "child"
    atomic_json(child / "next.json", second)
    longrun.prepare(parent / "arm", child / "next.json", child)
    after = check_arm(child / "arm")["resolved"]
    assert after["data"]["prefix"]["manifest_sha256"] == resolved["data_sha"]
    assert after["run_id"] != resolved["run_id"] and after["env"] == resolved["env"]
    assert learning_schedule(None, resolved) == learning_schedule(None, after)
    review = progress_review.decide(child, 8192)
    assert review["decision"] == "continue" and review["base_capacity"] == 32768 * 64
    progress_review.check(child, 8192, 32768)
    repeat = tmp_path / "repeat"
    repeated = dict(second, looks=[8192, 12288], stop=12288, review=dict(plan, max_steps=12288),
                    matched=dict(first["matched"], repeat_once=True))
    atomic_json(repeat / "next.json", repeated)
    longrun.prepare(parent / "arm", repeat / "next.json", repeat)
    replay = check_arm(repeat / "arm")["resolved"]
    assert replay["data"]["repeat_rows"] == trained
    assert replay["run_id"] != resolved["run_id"] and replay["env"] == resolved["env"]
    assert learning_schedule(None, resolved) == learning_schedule(None, replay)
    review = progress_review.decide(repeat, 8192)
    assert review["decision"] == "continue" and review["physical_rows"] == trained + reserved
    assert review["base_capacity"] == 2 * trained + reserved and review["repeated_rows"] == 0
    progress_review.check(repeat, 8192, 12288)

    # At equal duration, both children take the untouched update 8193.
    # Only the fresh child needs another 4,095 batches of materialized rows.
    fresh = tmp_path / "fresh"
    suffix = geometry(tmp_path / "fresh_rows", trained + reserved, (12288 - 8193) * 64,
                      resolved["data_sha"])
    atomic_json(fresh / "next.json", dict(repeated, matched=suffix))
    longrun.prepare(parent / "arm", fresh / "next.json", fresh)
    candidate = check_arm(fresh / "arm")["resolved"]
    assert candidate["data"]["prefix"]["rows"] == trained + reserved
    assert "repeat_rows" not in candidate["data"]
    assert candidate["run_id"] != replay["run_id"]
    assert candidate["lineage"] == replay["lineage"]
    assert candidate["optimizer"] == replay["optimizer"]
    assert learning_schedule(None, candidate) == learning_schedule(None, replay)
    review = progress_review.decide(fresh, 8192)
    assert review["decision"] == "continue" and review["base_capacity"] == 12288 * 64
    progress_review.check(fresh, 8192, 12288)


def test_resume_klm_pilot_on_same_text(tmp_path):
    from training.fit import learning_schedule
    from training import progress_review

    source = tmp_path / "data"
    spec = pack(source)
    meta = json.loads((source / "manifest.json").read_bytes())
    atomic_json(source / "manifest.json", dict(meta, rows=8193 * 64))
    spec.update(manifest_sha256=sha256_file(source / "manifest.json"), tokenizer="klm4k")
    clean = tmp_path / "clean"
    atomic_json(clean / "next.json", dict(looks=[256, 8192], stop=8192, parent_step=None,
                matched=spec, micro_rows=32, updates=490000, env=dict(T64_CONTEXT=512,
                T64_DENSE_ARCH="s1", T64_ENGRAM_O3_BITS=15)))
    longrun.prepare(longrun.PACKAGE / "inputs/ctrl", clean / "next.json", clean)
    control = check_arm(clean / "arm")["resolved"]
    control["optimizer"].update(schedule="wsd", lr_final=0.)
    control["run_id"] = run_id_of(control)
    atomic_json(clean / "arm/resolved.json", control)
    pilot = tmp_path / "kd"
    kd = dict(path=str(pilot / "kd.json"), config_sha256="d" * 64)
    atomic_json(pilot / "next.json", dict(looks=[256], stop=256, parent_step=None,
                kd=kd, control_arm_id=control["run_id"], env={}))
    longrun.prepare(clean / "arm", pilot / "next.json", pilot)
    a = check_arm(pilot / "arm")
    stage = pilot / "run/train256"
    ckpt = stage / longrun.checkpoint(256)
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"mock checkpoint")
    export = stage / "export.pt"
    export.write_bytes(b"mock export")
    atomic_json(stage / "receipt.json", dict(step=256, status="partial", progress=[16384, 256],
                lightning_ckpt=str(ckpt), export=str(export), export_sha256=sha256_file(export),
                run_id=a["run_id"], resolved_sha=a["resolved_sha"], kd=kd))
    plan = dict(control_export_sha256=sha256_file(export), panel_id="test", scorer_id="test",
                hypothesis="test", primary="test", question="test", max_steps=8192, max_gpu_hours=1.2)
    recipe = dict(looks=[256, 8192], stop=8192, parent_step=256, env={}, review=plan,
                  parent_stage=str(stage), matched=spec, control_arm_id=control["run_id"])
    child = tmp_path / "ce"
    atomic_json(child / "next.json", recipe)
    longrun.prepare(pilot / "arm", child / "next.json", child)
    result = check_arm(child / "arm")["resolved"]
    assert learning_schedule(None, result) == learning_schedule(None, control)
    assert result.pop("lineage")["parent_kd_config_sha256"] == kd["config_sha256"]
    assert dict(result, run_id=run_id_of(result)) == control
    assert progress_review.decide(child, 256)["decision"] == "continue"
    progress_review.check(child, 256, 8192)
    for change in [dict(control_arm_id="x"*64), dict(matched=dict(spec, tokenizer="pyra16k")),
                   dict(matched=dict(spec, path=str(tmp_path))), dict(looks=[256, 2048], stop=2048)]:
        with pytest.raises(ValueError):
            longrun.Recipe(**dict(recipe, **change)).resolve(pilot / "arm")
    altered = a["resolved"]
    altered["optimizer"]["lr"] *= 2.
    altered["run_id"] = run_id_of(altered)
    atomic_json(pilot / "arm/resolved.json", altered)
    receipt = json.loads((stage / "receipt.json").read_bytes())
    atomic_json(stage / "receipt.json", dict(receipt, run_id=altered["run_id"],
                resolved_sha=sha256_file(pilot / "arm/resolved.json")))
    with pytest.raises(ValueError, match="original CE control"):
        longrun.Recipe(**recipe).resolve(pilot / "arm")


@pytest.mark.parametrize("key", list(matched.VOCABS))
def test_reserved_batch_and_append(tmp_path, key):
    """Only materialize the last trained batch, the lookahead and one new batch."""
    import torch
    from training.module import FullN1

    spec = pack(tmp_path / "prefix")
    a = arm(tmp_path / "arm", spec, key)
    parent = matched.MatchedRows(spec["path"], key, 128)
    suffix = pack(tmp_path / "suffix", start=128, rows=64, prefix=spec["manifest_sha256"])
    child = json.loads(json.dumps(a["resolved"]))
    child["looks"] = [1, 3]
    matched.bind(child, dict(suffix, tokenizer=key), parent_step=1)
    facts = check_data(tmp_path / "suffix", child)
    combined = matched.MatchedRows(suffix["path"], key, facts["rows"], child["data"]["prefix"])
    np.testing.assert_array_equal(combined[63:128], parent[63:128])
    np.testing.assert_array_equal(combined[127:129][0], parent[127:128][0])
    assert len(combined) == 192 and len(parent) == 128

    # Advance the real Lightning loader to the study's absolute cursor without
    # writing half a million unneeded rows or simulating thousands of updates.
    cursor = 8192 * 64

    class Window:
        def __init__(self, rows):
            self.rows = rows

        def __getitem__(self, sl):
            return self.rows[sl.start - cursor + 64:sl.stop - cursor + 64]

    def observe(model, dense, sparse, params, batch, *args, **kwargs):
        n = int(batch[:, 4].sum())
        return dict(loss=1., grad_norm=1., live_inputs=n, valid_targets=n)

    path = tmp_path / "parent.ckpt"
    opts = namedtuple("Opts", "muon adamw")
    model = torch.nn.Module()
    model.embedding = torch.nn.Embedding(2, 1)
    lib = SimpleNamespace(model=SimpleNamespace(TOPK=0), schedule=Mock(learning_rate=lambda *a: .001),
                          distributed=SimpleNamespace(ranked_step=observe, RF=SimpleNamespace(ENGRAM_LR=1)))
    shared = dict(base=model, lib=lib, dense=opts(None, None), sparse=Mock(state_dict=lambda: {}),
                  params=[], rows=64, micro=32, schedule={}, output=tmp_path, export_meta={},
                  checkpoint_every=2048, updates=490000)
    original = FullN1(**shared, identity=dict(run_id=a["run_id"], resolved_sha=a["resolved_sha"]),
                      data=Window(parent), stop_at=8192)
    original.progress.update(step=8192, cursor=cursor)
    iter(original.train_dataloader())  # one draw from the dedicated loader generator
    saved = {}
    original.on_save_checkpoint(saved)
    torch.save(saved, path)
    assert saved["n1"]["progress"][:2] == [cursor, 8192]
    lineage = dict(parent_run_id=a["run_id"], parent_resolved_sha=a["resolved_sha"],
                   parent_step=8192, parent_checkpoint_sha256=sha256_file(path),
                   parent_trainer_commit=a["resolved"]["model"]["commit"])
    resumed = FullN1(**shared, identity=dict(run_id=run_id_of(child)), lineage=lineage,
                     data=Window(combined), stop_at=8194, resume_path=path)
    resumed.trainer = Mock(is_global_zero=False, global_rank=0, world_size=1)
    resumed.optimizers = lambda: (None, None)
    resumed.on_load_checkpoint(torch.load(path, weights_only=False))
    for batch in resumed.train_dataloader():
        resumed.training_step(batch, batch)
    assert [r["step"] for r in resumed.history] == [8193, 8194]
    assert resumed.history[0]["batch_sha256"] == saved["n1"]["next_batch"]
    assert resumed.history[1]["batch_sha256"] != saved["n1"]["next_batch"]
    assert resumed.progress["cursor"] == cursor + 128
    ids = np.load(tmp_path / "prefix" / f"{key}.ids.npy", mmap_mode="r+")
    ids[64, 0] -= 1
    with pytest.raises(RuntimeError, match="next-batch digest"):
        resumed.on_load_checkpoint(saved)
    with pytest.raises(ValueError, match="array differs"):
        check_data(tmp_path / "suffix", child)
