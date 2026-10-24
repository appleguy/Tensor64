import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import t64_cache_hf as ch

V, VS = 300, 64


def _proj(seed=0, v=V, vs=VS):
    rng = np.random.default_rng(seed)
    p = rng.integers(0, vs, size=v).astype(np.int64)
    p[rng.random(v) < 0.1] = -1
    p[0] = -1
    return p


class FakeLM(torch.nn.Module):
    """Deterministic stand-in: logits at the kept rows depend on the token id at that row and its predecessor."""

    def __init__(self, v=V):
        super().__init__()
        self.v = v
        g = torch.Generator().manual_seed(1)
        self.table = torch.randn(v, v, generator=g) * 3

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        ids = input_ids[0]
        lg = self.table[ids] + 0.5 * self.table[torch.roll(ids, 1)]
        if logits_to_keep is not None:
            lg = lg[logits_to_keep]
        return SimpleNamespace(logits=lg[None])


def _spec():
    return {"limits": {"max_samples": 10, "max_prompt_tokens": 50, "max_selected_rows": 100}, "teacher_bos_id": 7}


def _req():
    samples = []
    for sid, n in (("0:0", 9), ("0:1", 6), ("1:0", 12)):
        ids = [7] + [int(x) for x in np.random.default_rng(len(sid) + n).integers(8, V, size=n)]
        rows = [1, 2, 4, 5]
        samples.append({"sample_id": sid, "prompt_ids": ids, "logit_rows": rows, "student_positions": [0, 1, 3, 4]})
    return {"protocol": ch.PROTOCOL, "samples": samples}


def test_projector_matches_independent_numpy_reference():
    pj = ch.Projector(_proj(), VS, "cpu")
    lg = torch.randn(7, V) * 4
    ids, cond, mass = pj.rows(lg)
    for r in range(7):
        order, vals, m, _ = pj.reference_row(lg[r].numpy())
        assert ids[r].tolist() == order.tolist()
        assert np.abs(cond[r] - vals).max() < 1e-12
        assert abs(mass[r] - m) < 1e-12
    assert (np.diff(cond, axis=1) <= 1e-15).all() and (cond.sum(1) <= 1 + 1e-9).all()


def test_exact_ties_take_the_lowest_student_id_first():
    pj = ch.Projector(np.arange(40), 40, "cpu")
    lg = torch.zeros(1, 40)
    lg[0, 5] = lg[0, 3] = 10.0
    ids, cond, _ = pj.rows(lg)
    assert ids[0, :2].tolist() == [3, 5] and cond[0, 0] == cond[0, 1]


def test_width_mismatch_is_rejected():
    pj = ch.Projector(_proj(), VS, "cpu")
    with pytest.raises(ValueError, match="logit width"):
        pj.rows(torch.zeros(1, V + 1))


def test_chunk_layout_meta_and_no_overwrite(tmp_path):
    pj = ch.Projector(_proj(), VS, "cpu")
    entry = {"chunk_id": "chunk-000", "kind": "chunk", "micro_lo": 0, "micro_hi": 2, "verify_stride": 2}
    pins = {"spec_sha256": "s", "projection_sha256": "p", "projection_policy": "x", "engine": {"runtime": "fake"}}
    meta = ch.run_request(FakeLM(), _req(), entry, "r" * 64, pj, _spec(), tmp_path, pins, "cpu")
    z = np.load(tmp_path / "chunk-000.npz")
    n = 12
    assert meta["rows"] == n == len(z["micro"])
    for key, dt in (("micro", np.int32), ("b", np.int16), ("s", np.int16), ("logit_row", np.int16), ("ids", np.uint16),
                    ("vals", np.float32), ("mass", np.float32), ("tail", np.float32)):
        assert z[key].dtype == dt, key
    assert z["ids"].shape == (n, 32) and z["vals"].shape == (n, 32)
    assert (np.diff(z["vals"].astype(np.float64), axis=1) <= 1e-9).all()
    assert np.abs(z["tail"] - np.maximum(0.0, 1.0 - z["vals"].astype(np.float64).sum(1))).max() < 1e-6
    assert sorted(set(zip(z["micro"].tolist(), z["b"].tolist()))) == [(0, 0), (0, 1), (1, 0)]
    assert meta["verify"]["rows_checked"] == 6 and meta["verify"]["max_abs_value_diff"] < 4.2e-7
    assert meta["verify"]["top1_mismatch"] == 0 and meta["request_sha256"] == "r" * 64 and meta["schema"] == "t64-cache-chunk-v1"
    assert json.loads((tmp_path / "chunk-000.meta.json").read_text())["npz_sha256"] == meta["npz_sha256"]
    with pytest.raises(FileExistsError):
        ch.run_request(FakeLM(), _req(), entry, "r" * 64, pj, _spec(), tmp_path, pins, "cpu")


def test_verification_failure_writes_nothing(tmp_path, monkeypatch):
    pj = ch.Projector(_proj(), VS, "cpu")
    orig = ch.Projector.rows

    def corrupt(self, logits, sub=48):
        ids, cond, mass = orig(self, logits, sub)
        cond = cond.copy(); cond[:, 0] *= 0.99
        return ids, cond, mass

    monkeypatch.setattr(ch.Projector, "rows", corrupt)
    entry = {"chunk_id": "chunk-001", "kind": "chunk", "micro_lo": 0, "micro_hi": 2, "verify_stride": 1}
    with pytest.raises(ValueError, match="nothing written"):
        ch.run_request(FakeLM(), _req(), entry, "r" * 64, pj, _spec(), tmp_path, {}, "cpu")
    assert list(tmp_path.iterdir()) == []


def test_request_validation_rejects_bad_bos_and_ids():
    req = _req()
    req["samples"][0]["prompt_ids"][0] = 8
    with pytest.raises(ValueError, match="BOS"):
        ch.validate_request(req, _spec(), V)
    req = _req()
    req["samples"][1]["prompt_ids"][3] = V
    with pytest.raises(ValueError, match="outside the logit width"):
        ch.validate_request(req, _spec(), V)


def test_stop_rule_aborts_without_writing(tmp_path):
    pj = ch.Projector(_proj(), VS, "cpu")
    entry = {"chunk_id": "chunk-002", "kind": "chunk", "micro_lo": 0, "micro_hi": 2, "verify_stride": 1}
    with pytest.raises(RuntimeError, match="exceeds"):
        ch.run_request(FakeLM(), _req(), entry, "r" * 64, pj, _spec(), tmp_path, {}, "cpu", max_wall_s=1e-9)
    assert list(tmp_path.iterdir()) == []


def test_fp32_head_is_more_precise_than_bf16_model_logits():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(50, 16)
            self.lm_head = torch.nn.Linear(16, 50, bias=False)

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, use_cache=False, logits_to_keep=None):
            h = self.emb(input_ids)
            if logits_to_keep is not None:
                h = h[:, logits_to_keep]
            return SimpleNamespace(logits=self.lm_head(h))

    torch.manual_seed(0)
    m = Tiny().to(torch.bfloat16)
    head = ch.Fp32Head(m, block=20)
    ids = [3, 4, 5, 6, 7]
    lg = ch.teacher_logits(m, ids, [1, 3], "cpu", head)
    h = m.emb(torch.tensor([ids]))[0, [1, 3]].float()
    want = h @ m.lm_head.weight.float().T
    assert lg.dtype == torch.float32 and torch.allclose(lg, want, atol=1e-6)
    plain = ch.teacher_logits(m, ids, [1, 3], "cpu", None)
    assert (plain - want).abs().max() > 0  # the bf16 head rounds; the fp32 head does not


def test_mps_device_projects_in_float64_on_cpu():
    """Regression: the first Mac smoke died on `.double()` of an MPS tensor (no float64 on MPS)."""
    pj = ch.Projector(_proj(), VS, "mps")
    assert pj.pdev == "cpu" and pj.keep.device.type == "cpu"
    ref = ch.Projector(_proj(), VS, "cpu")
    torch.manual_seed(0)
    lg = torch.randn(5, len(_proj()))
    if torch.backends.mps.is_available():
        got = pj.rows(lg.to("mps"))
    else:
        got = pj.rows(lg)
    for a, b in zip(got, ref.rows(lg)):
        assert np.array_equal(a, b)
