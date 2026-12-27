"""Synthetic one-pass replies, from the indexed document boundary to the decay DAG."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from n1data import overlay
from n1data.openthink import examples
from training import longrun, mlflow_hook, progress_review
from training.chat_data import ANSWER, LF, QUESTION
from training.fit import learning_schedule
from training.identity import check_arm, run_id_of, sha256_file
from training.lineage import load_splice, splice_digest

PARENT, STEPS, ROWS = 32768, 2048, 64
STOP = PARENT + STEPS


def put(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    question = QUESTION + [11] + ANSWER
    docs = [question + [12, LF, 13, LF] + question + [14, 0],
            QUESTION + [15] + ANSWER + [16, 0],
            question + [17] * (511 - len(question)) + [0]]
    bins = [[0, 1], [2]]
    folder = tmp_path / "qa"
    folder.mkdir()
    (folder / "chat.bin").write_bytes(b"toy tokens")
    (folder / "chat.idx").write_bytes(b"toy index")
    n = sum(map(len, docs))
    put(folder / "manifest.json", dict(passes=1, context=512, tokenizer_sha256=overlay.TOKENIZER_SHA,
        unique_documents=3, unique_tokens=n, written=dict(documents=3, tokens=n),
        bin_sha256=sha256_file(folder / "chat.bin"), idx_sha256=sha256_file(folder / "chat.idx")))

    def read(prefix):
        assert prefix == folder / "chat"
        return docs, bins
    monkeypatch.setattr(overlay, "_whole_index", read)
    return folder, docs, bins


def test_complete_turns_even_at_row_end(indexed):
    folder, docs, bins = indexed
    planes, stats, _ = overlay.qa_rows(folder)
    x, y, seg, pos, mask = planes[0]
    assert y[mask > 0].tolist() == [12, LF, 13, LF, 14, 0, 16, 0]
    end = len(docs[0]) - 1
    assert (x[end], seg[end], pos[end], mask[end]) == (0, -1, 0, 0)
    assert (seg[end + 1], pos[end + 1]) == (1, 0)
    assert not mask[seg < 0].any()
    assert tuple(planes[1, [0, 1, 4], 510]) == (17, 0, 1)
    assert stats["turns"] == 4 and stats["eos_targets"] == stats["documents"] == 3
    assert stats["prompt_kept"] == 0 and stats["supervised_targets"] == planes[:, 4].sum()
    bins[1] = [0]
    with pytest.raises(RuntimeError, match="exactly once"):
        overlay.qa_rows(folder)


@pytest.mark.parametrize("change", [dict(passes=2), dict(unique_tokens=1), dict(tokenizer_sha256="a"*64),
                                     dict(bin_sha256="b"*64), dict(idx_sha256="c"*64)])
def test_wrong_or_repeated_source(indexed, change):
    manifest = indexed[0] / "manifest.json"
    put(manifest, {**json.loads(manifest.read_text()), **change})
    with pytest.raises(ValueError, match="one-pass"):
        overlay.qa_rows(indexed[0])


def test_no_row_truncation_or_silent_base_change(indexed, tmp_path):
    qa, docs, _ = indexed
    put(tmp_path / "manifest.json", dict(rows=STOP * ROWS))
    resolved = dict(updates=STOP, data_sha=sha256_file(tmp_path / "manifest.json"),
                    data=dict(global_rows=ROWS, context=512, random_seed=181218))
    out = tmp_path / "unused"
    with pytest.raises(ValueError, match="does not fit"):
        overlay.build(tmp_path, resolved, {}, 2, out, None, qa=qa)
    put(tmp_path / "manifest.json", dict(rows=1))
    with pytest.raises(ValueError, match="unspliced base"):
        overlay.build(tmp_path, resolved, {}, STEPS, out, None, qa=qa)
    assert not out.exists()
    docs[2].insert(-1, 11)
    with pytest.raises(RuntimeError, match="exceeds"):
        overlay.qa_rows(qa)


@pytest.fixture
def fork(tmp_path, indexed):
    # Reuse the package's graph fixture in place. All run identities and files are synthetic.
    arm = tmp_path / "arm"
    arm.mkdir()
    graph = arm / "model.keras.json"
    graph.symlink_to(longrun.PACKAGE / "inputs/ctrl/model.keras.json")
    put(tmp_path / "manifest.json", dict(rows=490000 * ROWS))
    base = dict(arm="ctrl", graph_sha=sha256_file(graph), model=dict(commit="f"*40, tag="toy"),
        commit="e"*40, seed=73, updates=490000, looks=[8192, PARENT], execution=dict(checkpoint_every=2048),
        optimizer=dict(schedule="wsd", lr=0.0016, lr_final=0., start_step=1, warmup=256),
        data_sha=sha256_file(tmp_path / "manifest.json"),
        data=dict(path=str(tmp_path), global_rows=ROWS, micro_rows=16, random_seed=181218, context=512))
    base["run_id"] = run_id_of(base)
    put(arm / "resolved.json", base)
    stage = tmp_path / "run" / f"train{PARENT}"
    ckpt = stage / longrun.checkpoint(PARENT)
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"pinned state")
    export = stage / "model.pt"
    export.write_bytes(b"toy export")
    put(stage / "receipt.json", dict(status="partial", run_id=base["run_id"], step=PARENT,
        resolved_sha=check_arm(arm)["resolved_sha"], lightning_ckpt=str(ckpt), progress=[PARENT*ROWS, PARENT],
        export=str(export), export_sha256=sha256_file(export), data_digest=base["data_sha"]))
    plan = dict(hypothesis="transfer", primary="free_answers", panel_id="fixed", scorer_id="native",
                question="More usable answers?", max_steps=STOP, max_gpu_hours=1,
                control_export_sha256=sha256_file(export))
    options = dict(env={}, looks=[PARENT, STOP], stop=STOP, decay_updates=STEPS, review=plan,
                   parent_step=PARENT, parent_stage=str(stage), l1=str(tmp_path / "frozen-l1"))
    finish = tmp_path / "finish"
    overlay.build(tmp_path, dict(base, updates=STOP), {}, STEPS, finish, None, qa=indexed[0])
    return arm, options, finish


def example(i, **fields):
    return json.dumps(dict(dict(question=f"Toy {i}?", answer="red", category="everyday-logic",
                                agree=True, trace="Toy clue.\nFinal answer: red"), **fields))


class ToyTokenizer:
    """Two marker sequences, a distinct question token and one token per reply word."""
    def no_padding(self):
        self.pad_off = True

    def no_truncation(self):
        self.cut_off = True

    def encode(self, text, add_special_tokens):
        assert self.pad_off and self.cut_off and not add_special_tokens
        if text.startswith("Question: "):
            assert text.endswith("\nAnswer:")
            ids = QUESTION + [100 + int(text.split("?")[0].split()[-1])] + ANSWER
        else:
            assert text.startswith(" ")
            ids = [42 if w == "red" else 43 for w in text.split()]
        return SimpleNamespace(ids=ids)


def test_openthink_one_pass_and_limits():
    rows = [example(i) for i in range(50)]
    rows[0] = example(0, answer="red " * 500, trace="Final answer: red")
    rows[1] = example(1, trace="why " * 498 + "Final answer: red")
    rows += [example(50, answer="red " * 501), example(2, question="  tOY  2?"),
             example(51, category="code-trace"), example(52, category="quantitative"),
             example(53, answer="red\nQuestion: again"), example(54, agree=False)]
    docs, stats = examples(rows, ToyTokenizer(), 181218)
    assert (docs, stats) == examples(rows, ToyTokenizer(), 181218)
    assert [doc[len(QUESTION)] for doc in docs] == list(range(100, 150))
    assert stats["input_records"] == 56
    assert stats["excluded"] == dict(answer_too_long=1, duplicate_question=1, category=2,
                                      role_marker=1, invalid_answer=1)
    assert stats["unavailable_traces"] == dict(incomplete_or_role_marker=1, trace_too_long=1)
    assert stats["eligible_traces"] == 48
    assert stats["trace_examples"] == stats["requested_traces"] == 1
    assert stats["trace_share"] == .02 and stats["concise_examples"] == 49
    assert stats["trace_targets"] == 6 and stats["concise_targets"] == 501 + 48*2
    assert stats["trace_target_share"] == 6/603
    assert len(docs[0]) == 512 and docs[0][-1] == 0 and docs[1][-2:] == [42, 0]
    assert [d[11:] for d in docs if 43 in d] == [[43, 43, 43, 43, 42, 0]]
    docs, stats = examples([example(i, trace="Final answer: red") for i in range(50)], ToyTokenizer(), 5)
    assert len(docs) == 50 and stats["requested_traces"] == 1 and stats["trace_examples"] == 0
    with pytest.raises(ValueError, match="No complete"):
        examples([example(0, answer="red " * 501)], ToyTokenizer(), 5)


def openthink_finish(tmp_path, arm, monkeypatch):
    from n1data import corpus
    source, tokenizer = tmp_path / "toy.jsonl", tmp_path / "tokenizer.json"
    source.write_text("\n".join(example(i) for i in range(50)))
    tokenizer.write_text("toy tokenizer")
    with pytest.raises(ValueError, match="tokenizer"):
        overlay.openthink_rows(source, tokenizer, 181218)
    for module in (overlay, corpus):
        monkeypatch.setattr(module, "TOKENIZER_SHA", sha256_file(tokenizer))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=SimpleNamespace(
        from_file=lambda _: ToyTokenizer())))
    monkeypatch.setattr(overlay, "_bins", lambda lengths: [list(range(25)), list(range(25, 50))])
    resolved = dict(check_arm(arm)["resolved"], updates=STOP)
    finish = tmp_path / "openthink"
    overlay.build(tmp_path, resolved, {}, STEPS, finish, None, openthink=source, tokenizer=tokenizer)
    meta = json.loads((finish / "overlay.json").read_bytes())["sources"]["qa"]
    assert set(meta) == {"jsonl", "whole"} and meta["whole"]["jsonl_sha256"] == sha256_file(source)
    stats = meta["whole"]
    assert stats["openthink"]["trace_share"] == .02
    assert stats["documents"] == stats["eos_targets"] == stats["turns"] == 50
    assert stats["supervised_targets"] == 49*2 + 6
    planes = np.load(finish / "planes.npy")
    y = planes[:, 1][planes[:, 4] > 0]
    assert sorted(y.tolist()) == [0]*50 + [42]*50 + [43]*4
    with pytest.raises(ValueError, match="only reply source"):
        overlay.build(tmp_path, resolved, {}, STEPS, finish, None, qa=tmp_path, openthink=source, tokenizer=tokenizer)
    return finish


def test_screened_sources_are_single_pass_and_bound(fork, indexed, tmp_path, monkeypatch):
    arm, options, _ = fork
    folder, docs, _ = indexed
    resolved = dict(check_arm(arm)["resolved"], updates=STOP)

    class Index(list):
        sequence_lengths = list(map(len, docs))

    monkeypatch.setattr(overlay, "_index", lambda prefix: Index(docs))
    monkeypatch.setattr(overlay, "_bins", lambda lengths: [[i] for i in range(len(lengths))])
    b, c = tmp_path / "b", tmp_path / "c"
    meta = dict(source_sha256=sha256_file(folder/"manifest.json"), excluded=1)
    for invalid in ([], [0, 0], [2, 1], [-1, 1], [3], [0.5]):
        with pytest.raises(ValueError, match="document IDs"):
            overlay.qa_rows(folder, invalid)
    with pytest.raises(ValueError, match="original digest"):
        overlay.build(tmp_path, resolved, {}, STEPS, b, None, qa=folder, qa_indices=[0, 2],
                      screening=dict(source_sha256="0"*64))
    assert not b.exists()
    overlay.build(tmp_path, resolved, {}, STEPS, b, None, qa=folder, qa_indices=iter([0, 2]), screening=meta)
    item = json.loads((b / "overlay.json").read_bytes())["sources"]["qa"]
    assert item["screening"] == meta and item["whole"]["original_documents"] == 3
    assert item["whole"]["selected_ids_sha256"] == subprocess.check_output(
        ["zhash", "-"], input=b"0\n2\n").split()[0].decode()
    assert item["whole"]["documents"] == 2 and item["whole"]["turns"] == 3
    assert 16 not in np.load(b / "planes.npy")[:, 1]

    openthink_finish(tmp_path, arm, monkeypatch)
    screened = {}
    lines = [(example(i)+"\n").encode() for i in range(50)]
    def once(fail):
        yield from lines
        if fail:
            raise RuntimeError("original verification failed at EOF")
        screened.update(source_sha256="e"*64, excluded=12)
    def stream(fail):
        overlay.build(tmp_path, resolved, {}, STEPS, c, None, openthink=once(fail),
                      tokenizer=tmp_path / "tokenizer.json", screening=screened)
    with pytest.raises(RuntimeError, match="at EOF"):
        stream(True)
    assert not c.exists()
    stream(False)
    item = json.loads((c / "overlay.json").read_bytes())["sources"]["qa"]
    assert item["jsonl"] is None and item["screening"] == screened
    assert item["whole"]["jsonl_sha256"] == subprocess.check_output(
        ["zhash", "-"], input=b"".join(lines)).split()[0].decode()
    assert {p.name for p in c.iterdir()} == {"positions.npy", "planes.npy", "splice.json", "overlay.json"}
    children = [longrun.Recipe(**options, finish=str(d) if d else None).resolve(arm)[0] for d in (None, b, c)]
    assert len({child["run_id"] for child in children}) == 3
    assert all(child["lineage"] == children[0]["lineage"] for child in children)


@pytest.mark.parametrize("openthink", [False, True])
def test_pinned_pair(fork, tmp_path, monkeypatch, openthink):
    arm, options, finish = fork
    if openthink:
        finish = openthink_finish(tmp_path, arm, monkeypatch)
    before = check_arm(arm)
    control, _ = longrun.Recipe(**options).resolve(arm)
    recipe = longrun.Recipe(**options, finish=str(finish))
    mixed, _ = recipe.resolve(arm)
    assert check_arm(arm) == before
    assert len({before["run_id"], control["run_id"], mixed["run_id"]}) == 3
    assert recipe.resolve(arm)[0] == mixed
    for k in ("lineage", "model", "optimizer", "execution", "seed", "updates", "data_sha"):
        assert mixed[k] == control[k]
    assert mixed["updates"] == 490000
    assert mixed["lineage"]["parent_checkpoint_sha256"] == sha256_file(
        Path(options["parent_stage"]) / longrun.checkpoint(PARENT))
    args = learning_schedule(None, mixed)["scheduler_args"]
    assert (args["lr_decay_steps"], args["wsd_decay_steps"], args["lr_wsd_decay_style"]) == (STOP, STEPS, "linear")

    spec = mixed["data"]["splice"]
    assert spec["start_row"] == PARENT * ROWS
    assert splice_digest(spec) != mixed["data_sha"]
    base = np.broadcast_to(np.int16(23), ((STOP+1)*ROWS, 5, 512))
    data = load_splice(base, spec)
    first, last = data.overlay_positions
    assert (PARENT+1)*ROWS <= first < last < (STOP-1)*ROWS
    assert np.array_equal(data[PARENT*ROWS:(PARENT+1)*ROWS], base[PARENT*ROWS:(PARENT+1)*ROWS])
    for i in (first, last):
        assert np.array_equal(data[i], data.overlay_rows[int(i == last)])
        for j in (i-1, i+1):
            if j not in (first, last):
                assert np.array_equal(data[j], base[j])
    assert np.array_equal(data[STOP*ROWS:], base[STOP*ROWS:])

    client = Mock()
    mlflow_hook._identity(client, "child", SimpleNamespace(data=tmp_path), {}, mixed, mixed["lineage"])
    inputs = [item for c in client.log_inputs.call_args_list for item in c.kwargs["datasets"]]
    assert [item.dataset.digest for item in inputs] == [mixed["data_sha"][:32], sha256_file(finish/"overlay.json")[:32]]
    assert ("OpenThink" in inputs[1].dataset.name) == openthink
    if openthink:
        tags = {call.args[1]: call.args[2] for call in client.set_tag.call_args_list}
        assert json.loads(tags["tensor64.openthink.mix"])["trace_targets"] == 6
        assert tags["tensor64.openthink.jsonl_sha256"] == sha256_file(tmp_path / "toy.jsonl")
    client.get_run.return_value.inputs.dataset_inputs = inputs
    client.log_inputs.reset_mock()
    mlflow_hook._identity(client, "child", SimpleNamespace(data=tmp_path), {}, mixed, mixed["lineage"], reattached=True)
    client.log_inputs.assert_not_called()


def test_lightning_restores_children_before_first_batch(fork, tmp_path, monkeypatch):
    """Use real Lightning checkpoint I/O and the trainer optimizers, with zero updates."""
    import lightning.pytorch as pl
    import torch
    from training.module import FullN1
    from training.trace import bind
    monkeypatch.syspath_prepend(str(longrun.PACKAGE.parent / "work/trainer_core"))
    monkeypatch.syspath_prepend(str(longrun.PACKAGE.parents[1]))
    from l1 import distributed, model, train
    from tools.profile_training import snapshot

    arm, options, finish = fork
    saved = check_arm(arm)
    parent = Path(options["parent_stage"])
    ckpt = parent / longrun.checkpoint(PARENT)
    rows = np.broadcast_to(np.int16(23), ((STOP + 1) * ROWS, 5, 512))
    trace = parent / "steps.jsonl"
    with trace.open("w") as f:
        for i in range(1, PARENT + 1):
            f.write('{"step":%d}\n' % i)

    class AtStart(Exception):
        pass

    class Stop(pl.Callback):
        def on_train_start(self, trainer, module):
            if module.resume_path is None:
                trainer.save_checkpoint(ckpt)
            raise AtStart

    def restore(resolved, out, resume=None):
        base = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Embedding(3, 2))
        weight, bias, table = base.parameters()
        dense = train.MuonAdamW(train.Muon([weight]), torch.optim.AdamW([bias]))
        sparse = train.RowAdam(table)
        data = resolved["data"]
        spec = data.get("splice")
        identity = dict(run_id=resolved["run_id"], resolved_sha=saved["resolved_sha"] if not resume else "c"*64,
                        data_digest=splice_digest(spec) if spec else resolved["data_sha"], seed=73)
        module = FullN1(base=base, dense=dense, sparse=sparse, params=[weight, bias],
            lib=SimpleNamespace(model=model, distributed=distributed),
            data=load_splice(rows, spec) if spec else rows, rows=ROWS, micro=16,
            schedule=learning_schedule(None, resolved), identity=identity, output=out, export_meta={},
            checkpoint_every=2048, stop_at=STOP, updates=490000, resume_path=resume, lineage=resolved.get("lineage"))
        if resume is None:
            module.progress.update(step=PARENT, cursor=PARENT*ROWS, live=71, supervised=29)
            dense.muon.state[weight]["momentum_buffer"] = torch.ones_like(weight)
            dense.adamw.state[bias].update(step=torch.tensor(float(PARENT)), exp_avg=torch.ones_like(bias),
                                           exp_avg_sq=torch.full_like(bias, 2))
            sparse.load_state_dict(dict(m=torch.ones_like(table), v=torch.full_like(table, 3),
                                        t=torch.tensor([1, 2, 3], dtype=torch.int32)))
        else:
            bind(out / "steps.jsonl", trace, PARENT)
        trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=1, callbacks=[Stop()], logger=False,
                             enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
        with pytest.raises(AtStart):
            trainer.fit(module, ckpt_path=resume, weights_only=False)
        assert not module.history
        return module

    original = restore(saved["resolved"], parent)
    before = snapshot(original)
    digest = sha256_file(ckpt)
    ot = openthink_finish(tmp_path, arm, monkeypatch)
    for name, overlay_path in (("control", None), ("reply", str(finish)), ("openthink", str(ot))):
        resolved, _ = longrun.Recipe(**options, finish=overlay_path).resolve(arm)
        restored = restore(resolved, tmp_path / name, ckpt)
        assert restored.progress == original.progress
        assert restored.restart["checkpoint_sha256"] == digest
        assert snapshot(restored) == before
        assert not (tmp_path / name / "checkpoints").exists()
    assert sha256_file(ckpt) == digest


@pytest.mark.parametrize("position", [PARENT*ROWS, (PARENT+1)*ROWS-1, (STOP-1)*ROWS, STOP*ROWS])
def test_reject_wrong_placement(fork, position):
    arm, options, finish = fork
    positions = np.load(finish/"positions.npy")
    positions[-1 if position >= (STOP-1)*ROWS else 0] = position
    np.save(finish/"positions.npy", positions)
    spec = finish / "splice.json"
    put(spec, dict(json.loads(spec.read_bytes()), positions_sha256=sha256_file(finish/"positions.npy")))
    record = finish / "overlay.json"
    put(record, dict(json.loads(record.read_bytes()), splice_sha256=sha256_file(spec)))
    with pytest.raises(ValueError, match="next batch|len\\(base\\)"):
        longrun.Recipe(**options, finish=str(finish)).resolve(arm)


def test_reject_mixed_parent_or_source(fork):
    arm, options, finish = fork
    with pytest.raises(ValueError, match="isolated decay"):
        longrun.Recipe(**dict(options, l1="relative"), finish=str(finish))
    with pytest.raises(ValueError, match="control export"):
        longrun.Recipe(**dict(options, review=dict(options["review"], control_export_sha256="0"*64)),
                       finish=str(finish)).resolve(arm)
    meta = finish / "overlay.json"
    put(meta, dict(json.loads(meta.read_bytes()), tail_updates=STEPS-1))
    with pytest.raises(ValueError, match="one-pass"):
        longrun.Recipe(**options, finish=str(finish)).resolve(arm)


def test_real_review_to_trainer_boundary(fork, tmp_path, monkeypatch):
    arm, options, finish = fork
    child = tmp_path / "child"
    put(child/"next.json", dict(options, finish=str(finish)))
    if os.getenv("SM"):
        def run(*args):
            cmd = [os.environ["SM"], *args, "-s", str(longrun.PACKAGE/"workflow/production.smk"), "--cores", "1",
                   "--config", "recipe=next.json", f"base={arm}", "python=no-gpu"]
            return subprocess.check_output(cmd, cwd=child, stderr=subprocess.STDOUT, text=True)
        assert f"train{STOP}" in run("-n", "production")
        run(f"run/reviews/{PARENT}.ok")
    else:
        longrun.prepare(arm, child/"next.json", child)
        assert progress_review.decide(child, PARENT)["decision"] == "continue"
    progress_review.check(child, PARENT, STOP)
    assert not (child / "run" / f"train{PARENT}").exists()
    trace = Mock()
    monkeypatch.setattr(longrun, "bind_trace", trace)
    def boundary(args, **kwargs):
        assert args[args.index("--l1")+1] == options["l1"]
        assert "--pinned-parent" in args
        assert Path(args[args.index("--resume")+1]) == Path(options["parent_stage"]) / longrun.checkpoint(PARENT)
        assert args[args.index("--stop-after")+1] == str(STOP)
        raise InterruptedError("synthetic launch boundary")
    monkeypatch.setattr(longrun, "subprocess", SimpleNamespace(run=boundary))
    with pytest.raises(InterruptedError, match="synthetic launch boundary"):
        longrun.stage(child, "no-gpu", STOP, arm)
    trace.assert_called_once_with(child/"run"/f"train{STOP}"/"steps.jsonl",
                                  Path(options["parent_stage"])/"steps.jsonl", PARENT)
    (finish/"planes.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="overlay planes"):
        longrun.stage(child, "no-gpu", STOP, arm)
