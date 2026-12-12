"""Cross-backend assertions with independent, fixed reference values."""
import json
from hashlib import sha256

import pytest

from trainer_core.l1 import export
from trainer_core.l1.architecture import R1Architecture, canonical


@pytest.mark.parametrize("f,mac", [(64, 49_545_216), (128, 52_494_336)])
def test_model_and_schedule(f, mac):
    program = R1Architecture(f)
    doc = json.loads(canonical(program.document()))
    assert R1Architecture.from_document(doc) == program
    assert program.digest == sha256(canonical(doc)).hexdigest()
    assert program.projection_mac == mac
    assert [v.history for v in program.visits] == list(range(18))
    assert [v.weight for v in program.core] == [f"core.{i}" for i in range(5)] * 3
    assert [v.tag for v in program.visits if v.inject_engram] == ["stem0"]
    assert [v.route_site for v in program.core] == list(range(15))
    assert [v.adapter for v in program.core] == [None] * 5 + [0] * 5 + [1] * 5
    assert [v.history for v in program.rereads] == [6, 11, 16]
    assert [v["site"] for v in export.trace_symbols()["rereads"]] == [4, 9, 14]
    assert program.reads == 21
    assert program.digest != R1Architecture(192 - f).digest
    program.check_config(json.loads(canonical(program.pack_config())))


def test_program_and_pack_reject_stale_pairings_before_large_writes(tmp_path):
    program = R1Architecture()
    old = program.identity()
    del old["architecture_sha256"], old["architecture"]
    program.check_identity(old, allow_legacy=True)
    with pytest.raises(ValueError):
        program.check_identity(old)
    for update in ({"passes": 2}, {"slots": 8}, {"refinement": 64}, {"reads": 18},
                   {"salts": [1]}, {"architecture_sha256": R1Architecture(64).digest}):
        with pytest.raises(ValueError):
            program.check_identity({**program.identity(), **update}, allow_legacy=True)
    for update in ({"kv_heads": 8}, {"architecture_sha256": ""}, {"context": 64}):
        with pytest.raises(ValueError):
            program.check_config({**program.pack_config(), **update})
    class Gate:
        shape = (128, 512)
    state = {"identity": R1Architecture(64).identity(), "model": {"wide.gate.weight": Gate()}}
    with pytest.raises(ValueError, match="architecture"):
        export.export_model(state, tmp_path / "stale.pack")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key,bad", [("history", 6), ("reads", 1), ("weight", "core.3")])
def test_reject_untested_programs(key, bad):
    doc = R1Architecture().document()
    doc["visits"][11][key] = bad
    with pytest.raises(ValueError, match="modified"):
        R1Architecture.from_document(doc)
    with pytest.raises(ValueError, match="refinement"):
        R1Architecture(96)

