"""A checkpoint tensor the exporters do not know must stop them, not vanish."""
import pytest

from trainer_core.l1 import decoder, export
from trainer_core.l1.tests.test_decoder import REFINEMENT, _state


def test_normal_checkpoint_loads():
    decoder.Weights(None, _state(), REFINEMENT)
    export.check_tensors(_state())


def test_trainer_model_state_is_fully_known():
    torch = pytest.importorskip("torch")
    from trainer_core.l1.model import R1

    with torch.device("meta"):
        names = R1().state_dict()
    export.check_tensors(names)


def test_extra_tensor_is_refused(tmp_path):
    state = _state() | {"attention_gate.weight": None}
    with pytest.raises(SystemExit, match="not exported.*attention_gate"):
        decoder.Weights(None, state, REFINEMENT)
    with pytest.raises(SystemExit, match="not exported.*attention_gate"):
        export.export_model({"model": state}, tmp_path / "pack.bin")
    assert not list(tmp_path.iterdir())
