"""Exercise the Compass recipe and trainer KD identity without model or corpus files."""
import json
from pathlib import Path

import pytest

from experiments import compass
from training import kd_adapter
from training.kd_identity import VERSION, canonical_config_sha256


@pytest.mark.parametrize("clamp", [0.1, 0.7, 1.0])
def test_compass_pair_and_runtime_clamp(monkeypatch, clamp):
    recipe = f"""
name = "n1-compass"
candidate = "n1.compass.32x3-kd1"
base = "ctrl"
updates = {compass.data.LIMIT}
looks = {compass.LOOKS}
seed = 73
data_manifest_sha256 = "{'0' * 64}"
route_clamp = {clamp}
engram_o4_bits = 18

[variants]
ce = 0.0
kd1 = 1.0

[data]
context = 512
packing = "{compass.data.PACKING}"
context_policy = "{compass.data.POLICY}"
global_rows = {compass.data.GLOBAL_ROWS}
micro_rows = 16
carry = 0

[teacher]
name = "ctxpilot-ext-c512-step34043"
sha256 = "{compass.TEACHER}"
checkpoint = "/fixture/teacher.pt"
vocab = 2048
topk = 64
temperature = 1.0
renorm_topk = false
""".encode()
    monkeypatch.setattr(compass, "read_file", lambda _: recipe)
    monkeypatch.setattr(compass, "_locations", lambda *args, **kwargs: None)
    monkeypatch.setattr(compass, "_inputs", lambda *args, **kwargs: ("0" * 64, "1" * 64))
    monkeypatch.setattr(compass, "check_arm", lambda _: {
        "arm": "ctrl", "run_id": "fixture", "graph": b"{}",
        "resolved": {"seed": 73, "env": {}, "execution": {}, "run_id": "fixture"},
    })

    _, files = compass.build(Path("/fixture"), Path("/fixture/data"), Path("/fixture/cache"))
    ce = json.loads(files["ce/resolved.json"])
    resolved = json.loads(files["kd1/resolved.json"])
    assert ce["env"]["T64_ROUTE_CLAMP"] == resolved["env"]["T64_ROUTE_CLAMP"] == str(clamp)
    raw = json.loads(files["kd1/kd.json"])
    assert raw.pop("version") == VERSION
    config = kd_adapter.KDConfig(**raw)
    monkeypatch.setattr(kd_adapter, "TeacherCache", lambda *args, **kwargs: CacheFixture())
    kd = kd_adapter.KDStep(config, context=512, global_rows=64, data_manifest_sha="0" * 64,
                           data_train_sha="2" * 64, min_rows=64)
    kd_adapter.check_resolved_distillation(resolved, kd)
    resolved["env"]["T64_ROUTE_CLAMP"] = "1.0" if clamp != 1.0 else "0.7"
    with pytest.raises(ValueError, match="differs from resolved env T64_ROUTE_CLAMP"):
        kd_adapter.check_resolved_distillation(resolved, kd)


class CacheFixture:
    topk = 64


@pytest.mark.parametrize(("clamp", "digest"), [
    (0.1, "7936778375d6e3257bda23926ccbe0e5516ea8c3804b2c83f0a02094b6fc7119"),
    (1.0, "2766f47ef703b9cfae9bf5e973d3b3a097325366cc44df2b50d09c2702e7d20f"),
])
def test_legacy_kd_digest(clamp, digest):
    assert kd_adapter.KDConfig().clamp == 0.1
    assert canonical_config_sha256(
        version=VERSION, cache_manifest_sha256="0" * 64, teacher_sha256="1" * 64,
        weight=1.0, temperature=1.0, renorm_topk=False, topk=64, context_policy="fixture",
        packing="n1data_pack_rows", overlap_prefix=0, carry=0, clamp=clamp,
    ) == digest
