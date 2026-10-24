"""t64_cache_hf.py end to end on a randomly initialised tiny NemotronH (Mamba-2 + MoE + attention) with a Nemotron-style packet:
BOS <s>=1, student EOS -> </s>=2, logit width = tokenizer vocab, EOS-pair P1 map. CPU, fp32, no weights from disk."""
import json

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "NemotronHForCausalLM"):
    pytest.skip("transformers without NemotronH", allow_module_level=True)

from test_teacher_cache_packet import _record, toks, BOS, EOS  # noqa: E402,F401
import teacher_cache_packet as cp  # noqa: E402
import teacher_p1_map as pm  # noqa: E402
import t64_cache_hf as ch  # noqa: E402


@pytest.fixture(scope="module")
def run(toks, tmp_path_factory):
    teacher, student, tp, sp = toks
    tmp = tmp_path_factory.mktemp("nemo")
    V = teacher.get_vocab_size(True)
    cfg = transformers.NemotronHConfig(
        vocab_size=V, hidden_size=64, layers_block_type=["linear_attention", "moe", "full_attention", "moe", "linear_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=64, moe_intermediate_size=32, n_routed_experts=4,
        num_experts_per_tok=2, mamba_num_heads=4, mamba_head_dim=16, ssm_state_size=16, n_groups=2, mamba_d_conv=4, mamba_expand=2,
        moe_shared_expert_intermediate_size=32, bos_token_id=BOS, eos_token_id=EOS, pad_token_id=0, tie_word_embeddings=False)
    torch.manual_seed(0)
    model_dir = tmp / "model"
    transformers.NemotronHForCausalLM(cfg).save_pretrained(model_dir)
    rec = _record(tmp, student)
    pm.main(["--teacher-tokenizer", str(tp), "--student-tokenizer", str(sp), "--logits-dim", str(V), "--eos-pair", f"{EOS}:0",
             "--label", "m", "--out", str(tmp / "map")])
    pk = tmp / "packet"
    cp.main(["--record", str(rec), "--student-tokenizer", str(sp), "--teacher-tokenizer", str(tp), "--bos-id", str(BOS), "--eos-id", str(EOS),
             "--projection", str(tmp / "map/m.P1_projection.npy"), "--projection-meta", str(tmp / "map/m.P1_meta.json"),
             "--model-id", "tiny-nemotron-h", "--chunk-out-dir", str(tmp / "chunks"), "--out", str(pk)])
    spec = json.loads((pk / "SPEC_CANDIDATE_NOT_ADMITTED.json").read_text())
    spec["cache"]["min_free_bytes"] = 1
    (pk / "SPEC_CANDIDATE_NOT_ADMITTED.json").write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
    base = ["--packet", str(pk), "--projection", str(tmp / "map/m.P1_projection.npy"), "--model-dir", str(model_dir),
            "--chunk-dir", str(tmp / "chunks"), "--label", "tiny", "--dtype", "fp32", "--device", "cpu"]
    return dict(tmp=tmp, pk=pk, base=base, plan=json.loads((pk / "PLAN.json").read_text()), chunks=tmp / "chunks", V=V)


def test_sentinel_then_resumable_chunks_on_nemotron_h(run):
    assert ch.main(run["base"] + ["--sentinel"]) == 0
    sm = json.loads((run["chunks"] / "sentinel.meta.json").read_text())
    s = run["plan"]["sentinel"]
    assert sm["rows"] == s["selected_rows"] and sm["verify"]["rows_checked"] == s["selected_rows"]       # stride 1: every row re-checked
    assert sm["verify"]["max_abs_value_diff"] <= ch.VALUE_TOL and sm["projection_policy"] == "shared-specials-v1+eos-pair"
    assert sm["engine"]["runtime"] == "hf-transformers" and sm["engine"]["label"] == "tiny"
    assert ch.main(run["base"]) == 0                                                                    # every incomplete chunk
    cm = json.loads((run["chunks"] / "chunk-000.meta.json").read_text())
    assert cm["rows"] == run["plan"]["chunks"][0]["selected_rows"]
    z = np.load(run["chunks"] / "chunk-000.npz")
    assert z["ids"].max() < 8192 and (z["vals"][:, :-1] >= z["vals"][:, 1:] - 1e-7).all() and (z["tail"] >= 0).all()
    assert (z["vals"].sum(1) + z["tail"] <= 1 + 1e-5).all() and (z["mass"] > 0).all()
    # resumable: a complete chunk is skipped by the driver and never overwritten by the writer
    before = (run["chunks"] / "chunk-000.npz").read_bytes()
    assert ch.main(run["base"]) == 0
    assert (run["chunks"] / "chunk-000.npz").read_bytes() == before
    with pytest.raises(FileExistsError):
        ch.main(run["base"] + ["--sentinel"])                                                          # same request again: writer refuses


def test_cpu_tool_verifies_the_nemotron_chunk_against_the_plan(run):
    tool = ("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/cache_writer_20261023/tools/t64_cache_tool.py")
    import importlib.util
    import os
    if not os.path.exists(tool):
        pytest.skip("Private t64_cache_tool.py absent")
    spec = importlib.util.spec_from_file_location("t64_cache_tool", tool)
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    plan, valid, index = t.load_plan(run["pk"] / "PLAN.json")
    cid, meta, errors = t.check_chunk(plan, valid, index, run["chunks"], plan["chunks"][0])
    assert cid == "chunk-000" and errors == [] and meta["projection_policy"] == "shared-specials-v1+eos-pair"
    import types
    assert t.cmd_sentinel(types.SimpleNamespace(plan=str(run["pk"] / "PLAN.json"), chunk_dir=str(run["chunks"]))) == 0   # sentinel rows == chunk-000 rows
