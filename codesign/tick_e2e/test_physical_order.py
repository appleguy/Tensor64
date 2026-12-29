"""Request order and hardware issue order can disagree."""
from .joint_physical import _Use, _assign


def use(t, order):
    return _Use(t, t + 3, order, order + 2, ((False, frozenset((0,)), (64,)),))


def test_reordered_request_still_excludes_live_owner():
    assert not list(_assign((use(0, 0), use(6, 6), use(1, 1)), 4))
    assert not list(_assign((use(0, 0), use(6, 6), use(3, 1)), 4))
    assert list(_assign((use(0, 0), use(6, 6), use(3, 3)), 4)) == [(64, 64, 64)]

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
