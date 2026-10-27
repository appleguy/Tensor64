from __future__ import annotations

import json
import shutil

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from subset_vocab_healing import (
    DoryAdapter,
    EmbeddingTrainConfig,
    EmbeddingTrainer,
    HeadOnlyTrainer,
    HeadTrainConfig,
    align_window,
    build_cache_provenance,
    build_p1_projection,
    build_student_to_teacher_map,
    evaluate_cache,
    panel_windows,
    row_nll_summary,
    run_paired_head_continuation,
    write_healed_targets,
    write_json_new,
    write_t0_state_cache,
)
from classify_alignment import classify_panel


TEXT = (
    "the quick brown fox jumps over the lazy dog. " * 12
    + "Wörld ünïcode ✓ text, naïve café 日本語. " * 8
    + "numbers 12345 and punctuation!? (ok) " * 12
)


def tokenizers(tmp_path):
    teacher = Tokenizer(models.BPE())
    teacher.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    teacher.decoder = decoders.ByteLevel()
    teacher.train_from_iterator(
        [TEXT],
        trainers.BpeTrainer(
            vocab_size=440,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    state = json.loads(teacher.to_str())
    student_state = json.loads(teacher.to_str())
    student_state["model"]["vocab"] = {
        token: token_id for token, token_id in state["model"]["vocab"].items() if token_id < 310
    }
    student_state["model"]["merges"] = state["model"]["merges"][: 310 - 256]
    student = Tokenizer.from_str(json.dumps(student_state))
    teacher.save(str(tmp_path / "teacher.json"))
    student.save(str(tmp_path / "student.json"))
    return teacher, student


class ToyTeacher:
    def __init__(self, vocab_size: int, hidden_size: int = 12):
        self.device = torch.device("cpu")
        torch.manual_seed(51)
        self.emb = torch.nn.Parameter(torch.randn(vocab_size, hidden_size) * 0.12)
        self.head = torch.nn.Parameter(torch.randn(vocab_size, hidden_size) * 0.10)
        self.scale = torch.ones(vocab_size)

    def hidden_from_embeddings(self, embeddings):
        return torch.tanh(torch.cumsum(embeddings, dim=0))

    def hidden(self, input_ids):
        return self.hidden_from_embeddings(self.emb[input_ids])

    def logits(self, hidden_states):
        return torch.nn.functional.linear(hidden_states, self.head) * self.scale

    def input_weight(self):
        return self.emb

    def output_weight(self):
        return self.head

    def output_scale(self):
        return self.scale


class TinyDory:
    def __init__(self):
        self.dev = torch.device("cpu")
        self.emb = torch.nn.Parameter(torch.randn(32, 8) * 0.1)
        self.weights = [torch.nn.Parameter(torch.randn(8, 8) * 0.1, requires_grad=False) for _ in range(3)]
        self.n_in, self.n_rec, self.nl, self.loops = 1, 1, 3, 2

    @staticmethod
    def justnorm(value):
        x = value.float()
        return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).to(value.dtype)

    def layer(self, index, value, positions, cache):
        return torch.tanh(torch.nn.functional.linear(value, self.weights[index])), cache

    def forward(self, ids, positions, loops=None):
        h = self.emb[ids]
        for i in range(self.n_in):
            h, _ = self.layer(i, h, positions, None)
        inp, state = h, h
        for _ in range(loops or self.loops):
            h = self.justnorm(state + inp)
            for i in range(self.n_in, self.n_in + self.n_rec):
                h, _ = self.layer(i, h, positions, None)
            state = self.justnorm(h)
        h = state
        for i in range(self.n_in + self.n_rec, self.nl):
            h, _ = self.layer(i, h, positions, None)
        return h, None


def test_alignment_projection_and_row_nll(toks):
    teacher, student = toks
    alignment = align_window(TEXT[:150], student, teacher)
    assert len(alignment.student_ids) == len(alignment.aligned)
    assert alignment.total_bytes == len(TEXT[:150].encode("utf-8"))
    assert (~alignment.aligned).any()
    s2t = build_student_to_teacher_map(student, teacher)
    projection = build_p1_projection(teacher, student)
    assert (s2t >= 0).all()
    assert (projection >= 0).any()
    logits = torch.randn(len(alignment.student_ids), student.get_vocab_size())
    summary = row_nll_summary(logits, torch.as_tensor(alignment.student_ids), alignment.aligned,
                              alignment.total_bytes)
    assert summary["aligned_rows"] + summary["unaligned_rows"] == summary["rows"]
    assert summary["aligned_nll_nats"] + summary["unaligned_nll_nats"] == pytest.approx(summary["nll_nats"])


def test_dory_adapter_input_gradient_matches_id_forward():
    model = TinyDory()
    adapter = DoryAdapter(model)
    ids = torch.tensor([3, 4, 5, 6], dtype=torch.long)
    expected = adapter.hidden(ids)
    embeds = model.emb[ids].detach().clone().requires_grad_(True)
    actual = adapter.hidden_from_embeddings(embeds)
    assert torch.allclose(actual, expected)
    actual.square().sum().backward()
    assert embeds.grad is not None and torch.isfinite(embeds.grad).all()
    assert embeds.grad.norm() > 0


def test_streaming_cache_head_t2_paired_and_eval(toks, tmp_path):
    teacher_tok, student_tok = toks
    student_to_teacher = build_student_to_teacher_map(student_tok, teacher_tok)
    p1_projection = build_p1_projection(teacher_tok, student_tok)
    adapter = ToyTeacher(teacher_tok.get_vocab_size())
    train_docs = tmp_path / "train_docs.jsonl"
    train_docs.write_text(json.dumps({"doc_id": "tiny_train", "text": TEXT}) + "\n", encoding="utf-8")
    train_ids = tmp_path / "train_ids.json"
    train_ids.write_text(json.dumps(["tiny_train"]), encoding="utf-8")
    eval_text = TEXT.replace("quick brown fox", "quick brown wolf")
    eval_docs = tmp_path / "eval_docs.jsonl"
    eval_docs.write_text(json.dumps({"doc_id": "tiny_eval", "text": eval_text}) + "\n", encoding="utf-8")
    eval_ids = tmp_path / "eval_ids.json"
    eval_ids.write_text(json.dumps(["tiny_eval"]), encoding="utf-8")
    official_ids = tmp_path / "official_eval_ids.json"
    official_ids.write_text(json.dumps(["tiny_eval"]), encoding="utf-8")
    train_provenance = build_cache_provenance(train_docs, train_ids, official_ids, "train")
    eval_provenance = build_cache_provenance(eval_docs, eval_ids, official_ids, "eval")
    with pytest.raises(ValueError, match="official evaluation"):
        build_cache_provenance(eval_docs, eval_ids, official_ids, "train")

    cache = tmp_path / "train_cache"
    summary = write_t0_state_cache(
        adapter,
        teacher_tok,
        student_tok,
        panel_windows(train_docs, train_ids, window_bytes=192),
        cache,
        teacher_bos_id=0,
        student_to_teacher=student_to_teacher,
        p1_projection=p1_projection,
        max_rows_per_shard=100,
        logits_chunk_rows=32,
        model_label="toy-random",
        cache_provenance=train_provenance,
    )
    assert summary["records"] > 1
    assert summary["unaligned_rows"] > 0
    assert len(list(cache.glob("shard_*.pt"))) > 1
    assert summary["split_label"] == "train"
    assert summary["source_doc_hashes"]["tiny_train"] == train_provenance["source_doc_hashes"]["tiny_train"]
    assert "docs_jsonl" in summary["source_file_hashes"]

    eval_cache = tmp_path / "eval_cache"
    eval_summary = write_t0_state_cache(
        adapter,
        teacher_tok,
        student_tok,
        panel_windows(eval_docs, eval_ids, window_bytes=192),
        eval_cache,
        teacher_bos_id=0,
        student_to_teacher=student_to_teacher,
        p1_projection=p1_projection,
        max_rows_per_shard=100,
        logits_chunk_rows=32,
        model_label="toy-random",
        cache_provenance=eval_provenance,
    )
    assert eval_summary["split_label"] == "eval"
    with pytest.raises(FileExistsError, match="nonempty state-cache"):
        write_t0_state_cache(
            adapter, teacher_tok, student_tok,
            panel_windows(train_docs, train_ids, window_bytes=192), cache,
            teacher_bos_id=0, student_to_teacher=student_to_teacher,
            p1_projection=p1_projection, cache_provenance=train_provenance,
        )
    teacher_path, student_path = tmp_path / "teacher.json", tmp_path / "student.json"
    teacher_tok.save(str(teacher_path))
    student_tok.save(str(student_path))
    alignment_report = classify_panel(
        str(train_docs), str(train_ids), str(student_path), str(teacher_path),
        window_bytes=192, cache_dir=str(cache),
    )
    assert alignment_report["totals"]["unaligned_rows"] == summary["unaligned_rows"]
    assert alignment_report["totals"]["unaligned_bpb_contribution"] is not None

    t1_cfg = HeadTrainConfig(out_dir=str(tmp_path / "t1"), max_steps=2, checkpoint_every=1)
    t1_first = HeadOnlyTrainer(cache, t1_cfg)
    first = t1_first.train(until_steps=1)
    assert first["step"] == 1
    t1_resume_cfg = HeadTrainConfig(out_dir=str(tmp_path / "t1"), max_steps=2,
                                    checkpoint_every=1, resume="auto")
    t1_resume = HeadOnlyTrainer(cache, t1_resume_cfg)
    second = t1_resume.train(until_steps=1)
    assert second["step"] == 2
    t1_checkpoint = second["checkpoint"]

    mismatched_cache = tmp_path / "cache_with_changed_source_hash"
    shutil.copytree(cache, mismatched_cache)
    mismatched_summary_path = mismatched_cache / "summary.json"
    mismatched_summary = json.loads(mismatched_summary_path.read_text(encoding="utf-8"))
    mismatched_summary["source_doc_hashes"]["tiny_train"] = "0" * 64
    mismatched_summary_path.write_text(json.dumps(mismatched_summary), encoding="utf-8")
    with pytest.raises(ValueError, match="ids/hashes"):
        HeadOnlyTrainer(
            mismatched_cache,
            HeadTrainConfig(out_dir=str(tmp_path / "t1"), max_steps=2,
                            checkpoint_every=1, resume="auto"),
        )

    t2_cfg = EmbeddingTrainConfig(out_dir=str(tmp_path / "t2"), max_steps=1)
    t2_trainer = EmbeddingTrainer(cache, adapter, t1_checkpoint, t2_cfg)
    t2_result = t2_trainer.train(until_steps=1)
    assert t2_result["status"] == "complete"

    paired_cfg = HeadTrainConfig(out_dir="unused", max_steps=1, learning_rate=0.0)
    with pytest.raises(ValueError, match="eval-provenance cache"):
        run_paired_head_continuation(
            cache, t1_checkpoint, tmp_path / "paired-overlap", paired_cfg, eval_cache_dir=cache
        )
    paired = run_paired_head_continuation(
        cache,
        t1_checkpoint,
        tmp_path / "paired",
        paired_cfg,
        eval_cache_dir=eval_cache,
    )
    assert set(paired["arms"]) == {"A", "B"}
    assert paired["arms"]["A"]["step"] == paired["arms"]["B"]["step"] == 1
    assert paired["paired_evaluation"]["documents"]
    assert paired["paired_evaluation"]["B_gain_bits_per_byte"] == pytest.approx(0.0)
    assert paired["evaluation_reuses_training_cache"] is False

    result = evaluate_cache(eval_cache, t1_checkpoint, t2_checkpoint=t2_result["checkpoint"], adapter=adapter)
    assert set(result["columns"]) == {"native", "T0", "T1", "T2"}
    assert result["columns"]["T2"]["bits_per_byte"] is not None
    assert result["columns"]["T1"]["aligned_rows"] + result["columns"]["T1"]["unaligned_rows"] == eval_summary["student_rows"]

    target_dir = tmp_path / "healed_targets_once"
    write_healed_targets(cache, t1_checkpoint, target_dir)
    with pytest.raises(FileExistsError, match="existing healed targets"):
        write_healed_targets(cache, t1_checkpoint, target_dir)

    report_path = tmp_path / "report.json"
    write_json_new(report_path, {"first": True})
    with pytest.raises(FileExistsError):
        write_json_new(report_path, {"replacement": True})


@pytest.fixture(scope="module")
def toks(tmp_path_factory):
    return tokenizers(tmp_path_factory.mktemp("tokenizers"))
