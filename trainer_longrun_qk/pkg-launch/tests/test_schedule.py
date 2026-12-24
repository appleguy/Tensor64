"""CPU parity and allowlist tests for the Megatron-Core schedule adapter."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from training import schedule as S
from training.lineage import check_schedule_tail

PKG0_PATHS = (
    "/srv/wNVM/t64/mainrun-20261220/gate/trainer/l1/schedule.py",
    "/srv/wNVM/t64/n1-stack/l1/326d386dd17501b9ca406ecf2d6696cf14e23873/work-n1q/trainer_core/l1/schedule.py",
)
SPEC = dict(kind="wsd", lr=0.0016, lr_final=0.0, warmup=256, start_step=1, updates=490000)
HOLD = 441000
DECAY = 49000


@pytest.fixture(scope="module")
def mcore():
    try:
        S._scheduler_class()
    except ImportError as exc:  # megatron-core 0.21 site is wrx80-only
        pytest.skip(f"megatron-core OptimizerParamScheduler unavailable: {exc}")


def normalize_spec(tail=None):
    return S.normalize(SPEC, schedule_tail=tail)


def test_normalize_records_megatron_scheduler_args_without_mcore():
    schedule = normalize_spec()
    assert schedule["scheduler"].endswith("OptimizerParamScheduler")
    args = schedule["scheduler_args"]
    assert args == {
        "init_lr": 0.0, "max_lr": 0.0016, "min_lr": 0.0,
        "lr_warmup_steps": 256, "lr_decay_steps": 490000,
        "lr_decay_style": "WSD", "start_wd": 0.0, "end_wd": 0.0,
        "wd_incr_steps": 490000, "wd_incr_style": "constant",
        "use_checkpoint_opt_param_scheduler": False,
        "wsd_decay_steps": 49000, "lr_wsd_decay_style": "linear",
    }
    assert schedule["schedule_tail"] == {"kind": "wsd-linear", "decay_start": HOLD,
                                         "decay_updates": DECAY}
    for kind, style in (("wsd-linear", "linear"), ("wsd-cosine", "cosine"),
                        ("wsd-exponential", "exponential"), ("wsd-minus_sqrt", "minus_sqrt"),
                        ("wsd_sqrt", "minus_sqrt")):
        tail_in = {"kind": kind, "decay_start": HOLD, "decay_updates": DECAY}
        assert check_schedule_tail({"parent_step": 425984, "schedule_tail": tail_in}) == tail_in
        out = normalize_spec(tail_in)
        assert out["lr_wsd_decay_style"] == style
        assert out["scheduler_args"]["lr_wsd_decay_style"] == style
        assert out["scheduler_args"]["wsd_decay_steps"] == DECAY
    with pytest.raises(ValueError):
        normalize_spec({"kind": "wsd-unknown", "decay_start": HOLD, "decay_updates": DECAY})
    with pytest.raises(ValueError):
        S.normalize(dict(SPEC, kind="cosine"), schedule_tail={"kind": "wsd-linear",
                                                               "decay_start": HOLD,
                                                               "decay_updates": DECAY})
    with pytest.raises(ValueError):
        normalize_spec({"kind": "wsd-linear", "decay_start": 100, "decay_updates": DECAY})


def _pkg0():
    for name in ("T64_PKG0_SCHEDULE", *PKG0_PATHS):
        path = Path(name)
        if path.is_file():
            spec = importlib.util.spec_from_file_location("pkg0_schedule", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    pytest.skip("pkg0 schedule.py not present on this host")


def test_parity_against_pkg0_full_245_schedule(mcore):
    old = _pkg0()
    ours = normalize_spec()
    theirs = old.normalize(dict(SPEC))
    # Full required decay/hold window plus warmup region and step 1.
    steps = list(range(425984, 490001)) + list(range(1, 301))
    for step in steps:
        a = S.learning_rate(ours, step)
        b = old.learning_rate(theirs, step)
        if b == 0:
            assert a == 0, (step, a, b)
        else:
            assert abs(a - b) <= 1e-9 * abs(b), (step, a, b, abs(a - b) / abs(b))
    assert S.learning_rate(ours, 1) == 0.0016 / 256
    for step in range(1, 257):
        assert S.learning_rate(ours, step) == 0.0016 * step / 256
    # Exact tested endpoints; update 441000 is still full lr, 441001 starts decay.
    assert S.learning_rate(ours, 441000) == 0.0016
    assert S.learning_rate(ours, 441001) == 0.0016 * (1 - 1 / 49000)
    assert S.learning_rate(ours, 489999) == 0.0016 * (1 - 48999 / 49000)
    assert S.learning_rate(ours, 490000) == 0.0
    assert S.learning_rate(ours, 425984) == 0.0016


def test_parity_1sqrt_and_other_tail_styles(mcore):
    max_lr, min_lr = 0.0016, 0.0
    for kind, style in (("wsd-linear", "linear"), ("wsd-cosine", "cosine"),
                        ("wsd-exponential", "exponential"),
                        ("wsd-minus_sqrt", "minus_sqrt"), ("wsd_sqrt", "minus_sqrt")):
        tail = {"kind": kind, "decay_start": HOLD, "decay_updates": DECAY}
        ours = normalize_spec(tail)

        def expected(step):
            if step <= 256:
                return max_lr * step / 256
            if step <= HOLD:
                return max_lr
            r = (step - HOLD) / DECAY
            if style == "linear":
                coeff = 1.0 - r
            elif style == "cosine":
                coeff = 0.5 * (math.cos(math.pi * r) + 1.0)
            elif style == "exponential":
                coeff = 2.0 * 0.5 ** r - 1.0
            else:  # minus_sqrt: 1 - sqrt tail
                coeff = 1.0 - math.sqrt(r)
            return min_lr + coeff * (max_lr - min_lr)

        steps = range(425984, 490001) if style in ("linear", "minus_sqrt") else \
            list(range(425984, 490001, 97)) + [HOLD, HOLD + 1, 489999, 490000]
        for step in steps:
            a = S.learning_rate(ours, step)
            b = expected(step)
            if b == 0:
                assert a == 0, (kind, step, a, b)
            else:
                assert abs(a - b) <= 1e-9 * abs(b), (kind, step, a, b)
        assert S.learning_rate(ours, 441000) == max_lr
        assert S.learning_rate(ours, 441001) == expected(441001)
        assert S.learning_rate(ours, 489999) == expected(489999)
        assert S.learning_rate(ours, 490000) == 0.0
        if style == "minus_sqrt":
            # The first decaying update is clearly below linear (1 - sqrt(1/49000)).
            assert S.learning_rate(ours, 441001) < 0.0016 * (1 - 1 / 49000)


def test_scheduler_drives_plain_torch_optimizer_param_groups(mcore):
    torch = pytest.importorskip("torch")
    param = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([{"params": [param], "weight_decay": 0.1, "lr_mult": 2.0}],
                                lr=0.0, weight_decay=0.1)
    ours = normalize_spec()
    scheduler = S.make_scheduler(optimizer, ours)
    scheduler.num_steps = 441000
    scheduler.step(0)
    assert optimizer.param_groups[0]["lr"] == 0.0016
    scheduler.step(1)
    assert optimizer.param_groups[0]["lr"] == 0.0016 * (1 - 1 / 49000)
    assert "lr_mult" in optimizer.param_groups[0]
