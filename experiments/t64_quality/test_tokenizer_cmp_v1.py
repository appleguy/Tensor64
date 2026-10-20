import base64
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.t64_quality.bpb_rescore_v1 import encode_pieces, score, validate_sample_rows
from experiments.t64_quality.build_tokenizer_cmp_v1 import (
    _encode_byte_pieces, _load_or_create_selection, _load_val_sample_exclusions,
    _ids_fit_vocab, _selection_metadata, _source_span_utf8_bytes, _take_probe,
    _validate_frozen_sample_metrics, compile_matched_corpora,
    _write_selection_plan, sha256_file,
)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as queue
from experiments.t64_quality.v2_training_adapter import (
    ByteMatchedDocumentOrderSampler, V2TrainerSamplerAdapter,
)


def _write_arm(root: Path, variant: int):
    root.mkdir(parents=True)
    knowledge = root / "knowledge"
    knowledge.mkdir()
    docs = {
        "general": [[3, 4, 0], [5, 6, 7, 0]],
        "simplewiki": [[8, 9, 0]],
        "facts": [[10, 11, 12, 0]],
    }
    family_root = {"general": root, "simplewiki": knowledge, "facts": knowledge}
    hashes = {}
    for family, family_docs in docs.items():
        # Different arm token counts model changed tokenization while retaining
        # the exact same document identities and deterministic family order.
        adjusted = family_docs if variant == 0 else [doc[:max(2, len(doc) - variant)] for doc in family_docs]
        flat, spans = [], []
        for index, ids in enumerate(adjusted):
            raw_id = f"{family}-{index}".encode()
            digest = hashlib.sha256(raw_id).hexdigest()
            lo = len(flat); flat.extend(ids); hi = len(flat)
            spans.append({"start": lo, "end": hi, "sha256": digest, "utf8_bytes": len(raw_id)})
            hashes[(family, index)] = (digest, len(raw_id))
        np.asarray(flat, dtype="<u2").tofile(family_root[family] / f"train_{family}.bin")
        (family_root[family] / f"train_{family}.doc_spans.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in spans), encoding="utf-8")
    order = [("general", 0), ("simplewiki", 0), ("general", 1), ("facts", 0)]
    (root / "training_order.jsonl").write_text("".join(
        json.dumps({"family": family, "ordinal": ordinal,
                    "sha256": hashes[(family, ordinal)][0],
                    "utf8_bytes": hashes[(family, ordinal)][1]}) + "\n"
        for family, ordinal in order), encoding="utf-8")
    return {"general": root, "simplewiki": knowledge, "facts": knowledge}


def test_byte_matched_sampler_keeps_document_sequence_across_vocab_arms(tmp_path):
    samplers = []
    for variant in range(3):
        root = tmp_path / f"arm{variant}"
        family_roots = _write_arm(root, variant)
        samplers.append(ByteMatchedDocumentOrderSampler(
            root, seq_len=8, mix={"general": .78, "simplewiki": .06, "facts": .16},
            eos_id=0, vocab_size=32, family_roots=family_roots))
    sequences = [[(family, sampler.docs[family][ordinal][2])
                  for family, ordinal in sampler.order] for sampler in samplers]
    assert sequences[0] == sequences[1] == sequences[2]
    assert [family for family, _ in samplers[0].order] == [
        "general", "simplewiki", "general", "facts"]
    assert len({sampler.total_tokens for sampler in samplers}) > 1


def test_byte_matched_adapter_seed_does_not_change_training_document_order(tmp_path):
    root = tmp_path / "arm08"
    family_roots = _write_arm(root, variant=0)
    (root / "build_manifest.json").write_text(json.dumps({
        "locked_eval_docs_excluded": 0,
        "policy_docs_excluded": 0,
    }), encoding="utf-8")
    options = {
        "root": root,
        "seq_len": 8,
        "mix": {"general": .78, "simplewiki": .06, "facts": .16},
        "eos_id": 0,
        "vocab_size": 32,
        "family_roots": family_roots,
        "training_order_path": root / "training_order.jsonl",
    }
    runs = [V2TrainerSamplerAdapter(seed=seed, **options) for seed in (1996, 1997)]
    assert runs[0].train.order == runs[1].train.order
    assert runs[0].train.total_bytes == runs[1].train.total_bytes


class _TinyTokenizer:
    def __init__(self):
        self.model = SimpleNamespace(
            tokenize=lambda piece: [SimpleNamespace(id=2) for _ in piece])

    def get_vocab_size(self, with_added_tokens=True):
        return 4

    def token_to_id(self, token):
        return {"<|endoftext|>": 0, "<|pad|>": 1}.get(token)

    def encode(self, text, is_pretokenized=False, add_special_tokens=False):
        value = text[0] if isinstance(text, list) else text
        return SimpleNamespace(ids=[2] * len(value))


class _UniformModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(max_seq_len=512, engram_v2=None)

    def forward(self, input_ids, left_ctx=None):
        logits = torch.zeros((*input_ids.shape, 4), device=input_ids.device)
        return logits, torch.zeros((), device=input_ids.device)


def test_bpb_uses_utf8_byte_denominator_and_reports_token_relation():
    tokenizer = _TinyTokenizer()
    val = [{"family": family, "content_pieces": ["abc"], "context_pieces": ["z"],
            "special_suffix": [], "utf8_bytes": 3}
           for family in ("general", "simplewiki", "facts")]
    g1 = [{"content_pieces": ["ab"], "utf8_bytes": 2}]
    result = score(_UniformModel(), tokenizer, val, g1, torch.device("cpu"), batch_size=2)
    for family in ("general", "simplewiki", "facts"):
        metric = result["val_rescore"][family]
        assert metric["nll_nats_per_token"] == pytest.approx(torch.log(torch.tensor(4.)).item())
        assert metric["bits_per_byte"] * metric["target_utf8_bytes"] * np.log(2) / metric["target_tokens"] == pytest.approx(metric["nll_nats_per_token"])
        assert metric["bytes_per_target_token"] == pytest.approx(1.0)
    assert result["g1_val"]["target_tokens"] == 3
    assert result["g1_val"]["bytes_per_target_token"] == pytest.approx(2 / 3)


def test_byte_mapped_piece_is_not_bytelevel_encoded_twice():
    from tokenizers import Tokenizer

    frozen = Tokenizer.from_file(str(Path(__file__).with_name("tokenizer.json")))
    piece = "Ġ"
    expected = [int(token.id) for token in frozen.model.tokenize(piece)]
    old_double_encoded = frozen.encode([piece], is_pretokenized=True,
                                       add_special_tokens=False).ids
    assert len(expected) == 1
    assert len(old_double_encoded) == 2
    assert _encode_byte_pieces(frozen, [piece]) == expected
    assert encode_pieces(frozen, [piece]) == expected


def test_compile_roundtrip_probes_stop_after_three_per_split():
    counts = {}
    assert [_take_probe(counts, ("general", "train")) for _ in range(5)] == [
        True, True, True, False, False]
    assert _take_probe(counts, ("general", "val")) is True
    assert _take_probe(counts, ("simplewiki", "train")) is True


def test_compile_token_bounds_check_uses_cached_vocab_size():
    assert _ids_fit_vocab([0, 2, 8191], 8192)
    assert not _ids_fit_vocab([-1, 2], 8192)
    assert not _ids_fit_vocab([0, 8192], 8192)
    assert _ids_fit_vocab([], 0)


def test_selection_plan_byte_count_can_be_revalidated_from_frozen_ids():
    ids = np.asarray([1, 2, 3, 0], dtype=np.uint16)
    assert _source_span_utf8_bytes(ids, {"start": 0, "end": 4},
                                   np.asarray([0, 1, 2, 3], dtype=np.uint8)) == 6


def test_compile_encode_batch_matches_individual_document_ids():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(__file__).with_name("tokenizer.json")))
    texts = ["hello world", " café and 東京", "line one\nline two"]
    batched = tokenizer.encode_batch(texts, add_special_tokens=False)
    individual = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    assert [encoding.ids for encoding in batched] == individual


def test_compile_reuses_valid_persisted_selection_and_order_plan(tmp_path):
    class NoopLimiter:
        def account(self, _byte_count):
            pass

    tokenizer_path = tmp_path / "tok08k" / "tokenizer.json"
    tokenizer_path.parent.mkdir()
    tokenizer_path.write_bytes(Path(__file__).with_name("tokenizer.json").read_bytes())
    args = SimpleNamespace(
        output_root=tmp_path, locked_audit_sha256="a" * 64, policy_sha256="b" * 64,
        seed=1996, total_tokens=10, encode_batch_size=4)
    manifests = {"general": {"_sha256": "c" * 64},
                 "simplewiki": {"_sha256": "d" * 64},
                 "facts": {"_sha256": "d" * 64}}
    raw_general, raw_facts = b"general-doc", b"facts-doc"
    general_sha = hashlib.sha256(raw_general).hexdigest()
    facts_sha = hashlib.sha256(raw_facts).hexdigest()
    selected = {
        "general": [{"source_ordinal": 0, "sha256": general_sha,
                     "utf8_bytes": len(raw_general), "fresh8k_tokens": 8}],
        "simplewiki": [],
        "facts": [{"source_ordinal": 0, "sha256": facts_sha,
                   "utf8_bytes": len(raw_facts), "fresh8k_tokens": 3}],
    }
    selected_tokens = {"general": 8, "simplewiki": 0, "facts": 3}
    quotas = {"general": 7, "simplewiki": 0, "facts": 3}
    order_rows = [
        {"family": "general", "ordinal": 0, "sha256": general_sha,
         "utf8_bytes": len(raw_general), "fresh8k_tokens": 8},
        {"family": "facts", "ordinal": 0, "sha256": facts_sha,
         "utf8_bytes": len(raw_facts), "fresh8k_tokens": 3},
    ]
    metadata = _selection_metadata(args, manifests, sha256_file(tokenizer_path), quotas)
    plan_path = tmp_path / "corpora_selection_plan.json"
    _write_selection_plan(plan_path, {
        "metadata": metadata, "selected": selected,
        "selected_tokens": selected_tokens, "order_rows": order_rows,
    }, NoopLimiter())

    loaded = _load_or_create_selection(
        args, manifests,
        {"general": [{"sha256": general_sha, "utf8_bytes": len(raw_general)}],
         "simplewiki": [],
         "facts": [{"sha256": facts_sha, "utf8_bytes": len(raw_facts)}]},
        source={}, forbidden={family: set() for family in ("general", "simplewiki", "facts")},
        val_hashes=set(), frozen=None, fresh8=None, quotas=quotas,
        monitor=None, limiter=NoopLimiter())
    assert loaded[:4] == (selected, selected_tokens, {general_sha, facts_sha}, order_rows)
    assert loaded[4] == plan_path


def test_compile_uses_distinct_train_and_val_shards_and_finalizes_all_arms(tmp_path, monkeypatch):
    from experiments.t64_quality import build_tokenizer_cmp_v1 as cmp

    class NoopLimiter:
        enabled = False

        def account(self, _byte_count):
            pass

    class NoopMonitor:
        def wait_io(self):
            pass

        def check(self):
            pass

    class FrozenStub:
        def token_to_id(self, token):
            return {"<|endoftext|>": 0, "<|pad|>": 1}.get(token)

        def get_vocab_size(self, with_added_tokens=True):
            return 512

        def id_to_token(self, token_id):
            return chr(33 + token_id % 80)

    class FreshTokenizer:
        def __init__(self, vocab_size):
            self.vocab_size = vocab_size
            self.next_id = 2
            self.ids_by_text = {}
            self.text_by_id = {}

        def get_vocab_size(self, with_added_tokens=True):
            return self.vocab_size

        def token_to_id(self, token):
            return {"<|endoftext|>": 0, "<|pad|>": 1}.get(token)

        def encode_batch(self, texts, add_special_tokens=False):
            result = []
            for text in texts:
                if text not in self.ids_by_text:
                    token_id = self.next_id
                    self.next_id += 1
                    self.ids_by_text[text] = [token_id]
                    self.text_by_id[token_id] = text
                result.append(SimpleNamespace(ids=self.ids_by_text[text]))
            return result

        def decode(self, ids, skip_special_tokens=False):
            return self.text_by_id[ids[0]]

    output_root = tmp_path / "out"
    general_root = tmp_path / "general"
    knowledge_root = tmp_path / "knowledge"
    general_root.mkdir()
    knowledge_root.mkdir()
    roots = {"general": general_root,
             "simplewiki": knowledge_root, "facts": knowledge_root}
    manifest_sha = {}
    for label, root in (("general", general_root), ("knowledge", knowledge_root)):
        manifest = {
            "schema": "t64-private-document-disjoint-corpus-v2",
            "tokenizer_sha256": "f" * 64,
            "source_group_split_verified": True,
            "training_tokenizer_changed": False,
            "programming_document_quarantine_sha256": "q" * 64,
            "english_only_no_code_screen": True,
            "source_manifest_sha256": label[0] * 64,
        }
        path = root / "build_manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        manifest_sha[label] = sha256_file(path)

    source_text = {}
    expected_shard = {}
    row_counts = {"general": 30, "simplewiki": 5, "facts": 10}
    for family, root in roots.items():
        for split, count in (("train", row_counts[family]), ("val", 2)):
            token_ids = []
            spans = []
            for ordinal in range(count):
                raw = f"{split}:{family}:{ordinal}".encode("ascii")
                digest = hashlib.sha256(raw).hexdigest()
                # Variable span lengths make train/val offsets diverge as well
                # as their contents, so an accidental train-map lookup fails.
                body = [3 + ordinal % 7] * (2 + ((ordinal + (split == "val")) % 3))
                body.append(0)
                lo = len(token_ids)
                token_ids.extend(body)
                spans.append({"start": lo, "end": len(token_ids), "sha256": digest,
                              "utf8_bytes": len(raw)})
                source_text[digest] = raw.decode("ascii")
                expected_shard[digest] = root / f"{split}_{family}.bin"
            np.asarray(token_ids, dtype="<u2").tofile(root / f"{split}_{family}.bin")
            (root / f"{split}_{family}.doc_spans.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in spans), encoding="utf-8")

    frozen_path = tmp_path / "frozen.json"
    frozen_path.write_text("{}", encoding="utf-8")
    frozen_sha = sha256_file(frozen_path)
    for root in (general_root, knowledge_root):
        manifest_path = root / "build_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["tokenizer_sha256"] = frozen_sha
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manifest_sha = {"general": sha256_file(general_root / "build_manifest.json"),
                    "knowledge": sha256_file(knowledge_root / "build_manifest.json")}

    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps({"corpus_manifest_sha256": manifest_sha["general"],
                                      "exact_hits": []}), encoding="utf-8")
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({
        "schema": "t64-policy-exclusion-list-v1",
        "corpus_manifest_sha256": manifest_sha["general"],
        "train": {"general": []},
    }), encoding="utf-8")
    audit_sha, policy_sha = sha256_file(audit_path), sha256_file(policy_path)

    for short in ("08k", "12k", "16k"):
        tokenizer_dir = output_root / f"tok{short}"
        tokenizer_dir.mkdir(parents=True)
        (tokenizer_dir / "tokenizer.json").write_text(short, encoding="ascii")

    args = SimpleNamespace(
        output_root=output_root, general_root=general_root, knowledge_root=knowledge_root,
        locked_audit=audit_path, locked_audit_sha256=audit_sha,
        policy_exclusions=policy_path, policy_sha256=policy_sha,
        frozen_tokenizer=frozen_path, total_tokens=25, selection_only=False,
        benchmark_docs=0, benchmark_output_root=None, encode_batch_size=8,
        seed=17, seq_len=8, batch_size=1, grad_accum=1,
    )

    def checked_load(_tokenizer, tokens, span, _limiter, verify_roundtrip=True):
        digest = span["sha256"]
        assert Path(tokens.filename) == expected_shard[digest]
        text = source_text[digest]
        return text, text.encode("ascii")

    monkeypatch.setattr(cmp, "FROZEN_SHA256", frozen_sha)
    monkeypatch.setattr(cmp, "_load_tokenizer", lambda _path: FrozenStub())
    monkeypatch.setattr(cmp, "_load_tokenizer_set", lambda _root, _limiter: {
        "08k": FreshTokenizer(8192), "12k": FreshTokenizer(12288),
        "16k": FreshTokenizer(16384),
    })
    monkeypatch.setattr(cmp, "_load_raw_text", checked_load)

    result = compile_matched_corpora(args, NoopMonitor(), NoopLimiter())

    assert result["training_order_rows"] > 0
    assert result["selected_documents_by_family"] == {"general": 10,
                                                       "simplewiki": 1,
                                                       "facts": 3}
    assert set(result["arms"]) == {"08k", "12k", "16k"}
    manifest = json.loads((output_root / "corpora_manifest.json").read_text(encoding="utf-8"))
    assert manifest["training_order_sha256_by_arm"] == {
        arm: result["arms"][arm]["training_order_sha256"]
        for arm in ("08k", "12k", "16k")}
    orders_by_arm = []
    for arm in ("08k", "12k", "16k"):
        final = output_root / f"corpora_{arm}"
        assert final.is_dir() and not final.with_name(final.name + ".tmp").exists()
        general_manifest = json.loads((final / "build_manifest.json").read_text(encoding="utf-8"))
        knowledge_manifest = json.loads(
            (final / "knowledge" / "build_manifest.json").read_text(encoding="utf-8"))
        assert general_manifest["docs_by_family_split"]["general:val"] == 2
        assert general_manifest["locked_eval_docs_excluded"] == 0
        assert general_manifest["policy_docs_excluded"] == 0
        assert general_manifest["training_byte_budget_utf8"] == result["training_utf8_bytes"]
        assert all(knowledge_manifest["docs_by_family_split"][f"{family}:val"] == 2
                   for family in ("simplewiki", "facts"))
        order_rows = [json.loads(line) for line in
                      (final / "training_order.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(order_rows) == result["training_order_rows"]
        orders_by_arm.append(order_rows)
        assert all((final / "knowledge" / f"train_{family}.doc_spans.jsonl").is_file()
                   for family in ("simplewiki", "facts"))
    assert orders_by_arm[0] == orders_by_arm[1] == orders_by_arm[2]
    assert not (output_root / "corpora_manifest.json.tmp").exists()


def test_frozen_sample_acceptance_gates_check_val_and_g1_source_counts():
    val = {"families": {
        "general": {"source_target_tokens": 1000, "target_utf8_bytes": 3780,
                    "target_tokens_by_tokenizer": {"frozen8k": 1000}},
        "simplewiki": {"source_target_tokens": 500, "target_utf8_bytes": 1800,
                       "target_tokens_by_tokenizer": {"frozen8k": 499}},
        "facts": {"source_target_tokens": 500, "target_utf8_bytes": 1900,
                  "target_tokens_by_tokenizer": {"frozen8k": 500}},
    }}
    g1 = {"source_target_tokens": 4000,
          "target_tokens_by_tokenizer": {"frozen8k": 4000}}
    checks = _validate_frozen_sample_metrics(val, g1)
    assert checks["frozen8k_val_count_delta_fraction"] == pytest.approx(1 / 2000)
    assert checks["frozen8k_general_val_bytes_per_target_token"] == pytest.approx(3.78)
    assert checks["frozen8k_g1_source_target_tokens"] == 4000

    val["families"]["general"]["target_tokens_by_tokenizer"]["frozen8k"] = 989
    with pytest.raises(ValueError, match="exceeds 0.5%"):
        _validate_frozen_sample_metrics(val, g1)

    val["families"]["general"]["target_tokens_by_tokenizer"]["frozen8k"] = 1000
    g1["target_tokens_by_tokenizer"]["frozen8k"] = 3999
    with pytest.raises(ValueError, match="source-id count"):
        _validate_frozen_sample_metrics(val, g1)


def test_val_sample_exclusions_include_pinned_policy_list(tmp_path, monkeypatch):
    from experiments.t64_quality import train_t64cs

    audit_root = tmp_path / "audit"
    audit_root.mkdir()
    audit_path = audit_root / "audit.json"
    audit_path.write_text("{}", encoding="utf-8")
    audit_sha = hashlib.sha256(audit_path.read_bytes()).hexdigest()

    general_root = tmp_path / "general"
    general_root.mkdir()
    manifest = general_root / "build_manifest.json"
    manifest.write_text("manifest", encoding="utf-8")
    pinned = hashlib.sha256(manifest.read_bytes()).hexdigest()

    policy_path = tmp_path / "policy_exclusions.json"
    policy = {
        "schema": "t64-policy-exclusion-list-v1",
        "corpus_manifest_sha256": pinned,
        "train": {"general": ["a" * 64]},
        "val": {"general": ["b" * 64]},
    }
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    policy_sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()

    base = {"train": {"general": {"c" * 64}},
            "val": {"general": {"d" * 64}}}
    monkeypatch.setattr(
        train_t64cs, "load_locked_eval_exclusions",
        lambda _root, _arm: (base, pinned))
    exclusions, actual_pinned = _load_val_sample_exclusions(
        audit_root, audit_path, audit_sha, general_root, policy_path, policy_sha)

    assert actual_pinned == pinned
    assert exclusions["val"]["general"] == {"d" * 64, "b" * 64}
    assert exclusions["train"]["general"] == {"c" * 64, "a" * 64}


def test_frozen_g1_sample_validation_counts_appended_eos():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(__file__).with_name("tokenizer.json")))
    pieces = ["Ġhello"]
    raw = b" hello"
    row = {
        "content_pieces": pieces,
        "append_eos": True,
        "utf8_bytes": len(raw),
        "utf8_bytes_b64": base64.b64encode(raw).decode("ascii"),
        "utf8_bytes_sha256": hashlib.sha256(raw).hexdigest(),
        "target_tokens_by_tokenizer": {
            "frozen8k": len(encode_pieces(tokenizer, pieces, ["<|endoftext|>"]))},
    }
    assert validate_sample_rows(
        [row], tokenizer,
        "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66",
    ) == "frozen8k"


def test_bpb_rescore_runs_a_tiny_real_t64cs_model():
    cfg = T64CSConfig(vocab_size=4, d_model=32, n_heads=2, n_kv_heads=1, head_dim=16,
                      max_seq_len=32, n_physical_layers=1, loops=1,
                      shared_ffn_hidden=32, use_moe=False, use_engram=False,
                      core_resident=True, n_groups=1, kv_share_loops=True)
    model = T64CSHybrid(cfg).eval()
    tokenizer = _TinyTokenizer()
    val = [{"family": family, "content_pieces": ["abc"], "context_pieces": ["z"],
            "special_suffix": [], "utf8_bytes": 3}
           for family in ("general", "simplewiki", "facts")]
    g1 = [{"content_pieces": ["ab"], "utf8_bytes": 2}]
    result = score(model, tokenizer, val, g1, torch.device("cpu"), batch_size=2)
    assert all(math.isfinite(row["bits_per_byte"]) for row in result["val_rescore"].values())
    assert math.isfinite(result["g1_val"]["bits_per_byte"])


def test_custom_vocabulary_checkpoint_loads_for_factual_eval(tmp_path):
    from experiments.t64_quality.eval_factual_likelihood_v1 import load_model
    cfg = T64CSConfig(vocab_size=16, d_model=32, n_heads=2, n_kv_heads=1, head_dim=16,
                      max_seq_len=32, n_physical_layers=1, loops=1,
                      shared_ffn_hidden=32, use_moe=False, use_engram=False,
                      core_resident=True, n_groups=1, kv_share_loops=True)
    source = T64CSHybrid(cfg)
    checkpoint = tmp_path / "custom_vocab.pt"
    torch.save({"arch": "t64cs_hybrid", "arch_config": asdict(cfg),
                "model_state_dict": source.state_dict(), "qat_enabled": False,
                "qat_bits": 4, "step": 1, "steps": 1}, checkpoint)
    loaded, meta = load_model(checkpoint, torch.device("cpu"), expected_vocab_size=16)
    assert loaded.cfg.vocab_size == 16
    assert meta["checkpoint_class"] == "t64cs_hybrid_custom_vocabulary"


def test_existing_queue_commands_remain_byte_identical(monkeypatch):
    expected = {
        ("train", "L10_g11"): "806604f7da26349cec11b1594ef99719403f72b80ddd1f59159073b3410a6718",
        ("eval", "L10_g11_eval"): "91bfedcb83edb18b7f8caf3f4023034e712adcbc66a69e7e384a2d39ea44a192",
        ("train", "L20_g3"): "07ac93d81b7a380b482489d16b92788b1ee309766ab077ce8fa11fb3bc755ddb",
        ("eval", "L20_g3_eval"): "033ab32c8dab0bb0083d41679c351a181cba38b0fb4fe832de64537c48b3edc7",
        ("train", "L30_resident_core"): "2889204ad79c527b50e45c48ec5ad6092c6e870e9cc95a908ebaeeb365f69793",
        ("eval", "L30_resident_core_eval"): "e82034dd8a3b0d3586a68f199b8acb0ceb4ebff377b7433d0f6bbb05e3a8d50d",
        ("train", "L35_resident_core_big_int3"): "65db7e4b553cd8fff14b535fd73fcab39cdf556bad9c0b9d47aca0e6e3aa4b66",
        ("eval", "L35_resident_core_big_int3_eval"): "8f4824d1e18c60b4e8e2a7cd2e9b008c1d8b3d30c0a2a59dfa8a5c889e6780a5",
        ("train", "L40_unique12"): "70c9c4e25972f5f5e4af794af1211b6976f9fdd5444aa19620ca2ef43c79660e",
        ("eval", "L40_unique12_eval"): "1b2aefd00daf337f19d0ad2d325d7d2d6e3616b527a20cf0651039682b5b7b2f",
        ("train", "L50_g11_noloop"): "d76a059e28cfeed5d5a8882e0d162e15a40432a52f5dc4dc39451045eb2e53ca",
        ("eval", "L50_g11_noloop_eval"): "eb4fe68d9bea88133cb2442b3690df6cfc776614bac695ee0deaa5936792a440",
        ("train", "L60_g3_int3"): "e54c983a9fffdfcf7157f5022e07ac9dda6c7d5cf66ace59498c8f6b79f4cf21",
        ("eval", "L60_g3_int3_eval"): "be966744948c0535822162cd12b4477772e187cf9402e1e53f8ebdb75a7c3427",
    }
    original_is_file = Path.is_file
    run_prefix = str(queue.RUNS)

    def is_file(path):
        if str(path).startswith(run_prefix) and str(path).endswith(".pt"):
            return True
        return original_is_file(path)

    monkeypatch.setattr(Path, "is_file", is_file)
    monkeypatch.setattr(queue, "sha", lambda path: "0" * 64)
    state = queue.initial_state()
    rendered = {}
    for row in state["jobs"]:
        command = queue.command(row)
        rendered[(row["kind"], row["id"])] = hashlib.sha256(
            json.dumps(command, separators=(",", ":")).encode()).hexdigest()
    assert rendered == expected


def test_queue_renders_custom_tokenizer_corpus_and_byte_order_options(monkeypatch):
    job_id = "T08"
    root = r"T:\z-scratch\t64q1\tok_cmp_20261019\corpora_08k"
    train = {
        "steps": 123,
        "warmup": 6,
        "qat_start_frac": 0.85,
        "ckpt_every": 31,
        "val_every": 1000,
        "max_exposure": 4.0,
        "mix": "general=0.78,simplewiki=0.06,facts=0.16",
        "extra_corpus_roots": [root + r"\knowledge"],
        "family_max_exposure": "simplewiki=6,facts=6.5",
        "policy_exclusion_list": root + r"\policy_exclusions.json",
        "policy_exclusion_sha256": "a" * 64,
        "lr_schedule": "wsd",
        "wsd_cooldown_frac": 0.10,
        "tokenizer": r"T:\z-scratch\t64q1\tok_cmp_20261019\tok08k\tokenizer.json",
        "v2_corpus_root": root,
        "locked_eval_audit_root": root,
        "locked_eval_recipe": root + r"\locked_eval_recipe.json",
        "training_order_file": root + r"\training_order.jsonl",
    }
    monkeypatch.setattr(queue, "EXTRA_ARCH", {job_id: {"d_model": 512}})
    monkeypatch.setattr(queue, "EXTRA_TRAIN", {job_id: train})
    monkeypatch.setattr(queue, "EXTRA_QAT_BITS", {job_id: 4})
    monkeypatch.setattr(queue, "EXTRA_KEEP_CKPTS", {job_id: 4})

    command = queue.command({"run": job_id, "kind": "train"})
    for flag, value in (
        ("--tokenizer", train["tokenizer"]),
        ("--v2-corpus-root", root),
        ("--locked-eval-audit-root", root),
        ("--locked-eval-recipe", train["locked_eval_recipe"]),
        ("--training-order-file", train["training_order_file"]),
        ("--policy-exclusion-list", train["policy_exclusion_list"]),
        ("--policy-exclusion-sha256", train["policy_exclusion_sha256"]),
        ("--extra-corpus-root", root + r"\knowledge"),
    ):
        assert command[command.index(flag) + 1] == value
    assert command[command.index("--steps") + 1] == "123"
    checkpoint = queue.eval_ckpt(job_id)
    original_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: True if path == checkpoint else original_is_file(path))
    monkeypatch.setattr(queue, "sha", lambda _path: "0" * 64)
    eval_command = queue.command({"run": job_id, "kind": "eval"})
    assert eval_command[eval_command.index("--tokenizer") + 1] == train["tokenizer"]


def test_tokcmp_static_queue_places_t08b_last_with_only_seed_changed(monkeypatch):
    queue_path = Path(__file__).with_name("queue_long_v2_append_tokcmp_v1.json")
    rows = json.loads(queue_path.read_text(encoding="utf-8"))
    assert [row["id"] for row in rows] == [
        "T08", "T08_bpb", "T08_mc600_bytes",
        "T12", "T12_bpb", "T12_mc600_bytes",
        "T16", "T16_bpb", "T16_mc600_bytes",
        "T08b", "T08b_bpb", "T08b_mc600_bytes",
    ]

    by_id = {row["id"]: row for row in rows}
    train_ids = [row["id"] for row in rows if "arch" in row]
    assert train_ids == ["T08", "T12", "T16", "T08b"]
    for arm, short, seed in (("T08", "08", 1996), ("T12", "12", 1996),
                             ("T16", "16", 1996), ("T08b", "08", 1997)):
        train = by_id[arm]["train"]
        corpus_root = rf"T:\z-scratch\t64q1\tok_cmp_20261019\corpora_{short}k"
        assert train["seed"] == seed
        assert train["tokenizer"].endswith(rf"tok{short}k\tokenizer.json")
        assert train["v2_corpus_root"] == corpus_root
        assert train["training_order_file"] == corpus_root + r"\training_order.jsonl"
        assert train["extra_corpus_roots"] == [corpus_root + r"\knowledge"]
        assert by_id[arm]["qat_bits"] == 4
        assert train["qat_start_frac"] == 0.85
        assert train["lr_schedule"] == "wsd"
        assert train["wsd_cooldown_frac"] == 0.10
    assert by_id["T08"]["train"]["seed"] == 1996
    assert by_id["T08b"]["train"]["seed"] == 1997
    for key in by_id["T08"]:
        if key in {"id", "description"}:
            continue
        if key == "train":
            expected_train = dict(by_id["T08"]["train"], seed=1997)
            assert by_id["T08b"]["train"] == expected_train
        else:
            assert by_id["T08b"][key] == by_id["T08"][key]
    assert by_id["T08"]["train"]["training_order_file"] == by_id["T08b"]["train"]["training_order_file"]
    assert by_id["T08"]["train"]["steps"] == by_id["T08b"]["train"]["steps"]
    assert by_id["T08"]["train"]["qat_start_frac"] == by_id["T08b"]["train"]["qat_start_frac"]
    assert by_id["T08"]["train"]["lr_schedule"] == by_id["T08b"]["train"]["lr_schedule"] == "wsd"
    assert by_id["T08"]["train"]["wsd_cooldown_frac"] == by_id["T08b"]["train"]["wsd_cooldown_frac"]

    for arm in train_ids:
        bpb = by_id[arm + "_bpb"]["bpb_eval"]
        mc600 = by_id[arm + "_mc600_bytes"]["factual_eval"]
        assert bpb["of"] == mc600["of"] == arm
        assert bpb["tokenizer"] == mc600["tokenizer"] == by_id[arm]["train"]["tokenizer"]
        assert bpb["val_windows"].endswith(r"val_rescore_windows.jsonl")
        assert bpb["g1_windows"].endswith(r"g1_val_documents.jsonl")
        assert mc600["normalization_unit"] == "bytes"

    state = queue.initial_state()
    taken = {row["id"] for row in state["jobs"]}
    for row in rows:
        queue.validate_append_entry(row, taken)
        queue.append_rows(state, row)
        taken.update(job["id"] for job in state["jobs"] if job["id"] not in taken)

    for name in ("EXTRA_ARCH", "EXTRA_QAT_BITS", "EXTRA_KEEP_CKPTS", "EXTRA_TRAIN",
                 "BPB_EVAL", "FACTUAL_EVAL"):
        monkeypatch.setattr(queue, name, {})
    queue.register_appended(state)
    original_is_file = Path.is_file
    for arm in train_ids:
        tokenizer_file = by_id[arm]["train"]["tokenizer"]
        for suffix in ("_bpb", "_mc600_bytes"):
            checkpoint = queue.eval_ckpt(arm + suffix)
            monkeypatch.setattr(Path, "is_file",
                                lambda path, cp=checkpoint: path == cp or original_is_file(path))
            command = queue.command({"run": arm + suffix, "kind": "eval"})
            assert command[command.index("--tokenizer") + 1] == tokenizer_file
            if suffix == "_mc600_bytes":
                assert command[command.index("--normalization-unit") + 1] == "bytes"
