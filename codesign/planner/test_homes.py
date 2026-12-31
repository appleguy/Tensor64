"""homes.py on a made-up model: a plan that is right passes, each seeded error is caught, and the bound is exact where the answer is known"""
import copy, sys, pathlib
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from codesign.planner import homes as h
from codesign.tick_e2e.verify_schedule import verify_schedule


def plan():
    """a: in ram. b, c: in cart. d: read after the gate. e: read early on a guess, x: a wrong guess. One landing, so each transfer waits for the use before"""
    use = lambda n, a, b, g=None: dict(name=n, first=a, last=b, gate_time=20. if g is not None else -1e18, gate=g)
    tr = lambda n, u, src, a, b, rel: dict(name=n, use=u, source=src, bytes=100, to=5000, start=a, end=b, released=rel)
    rd = lambda n, u, to, a, b, rel, guess: dict(names=n, uses=u, sizes=[100] * len(n), to=to, bytes=100 * len(n), start=a, end=b, released=rel, guess=guess)
    return dict(memory=dict(cart=[(0, 1000, "")], ram=[(5000, 5100, "landing"), (6000, 6100, "kept")]),
                homes=[("ram", 6000, 100, "a"), ("cart", 0, 100, "b"), ("cart", 104, 100, "c")], gates=[(1, 20.)],
                uses=[use("a", 0., 5.), use("b", 10., 18.), use("c", 28., 32.), use("e", 37., 40., 0), use("d", 45., 50., 0)],
                transfers=[tr("b", 1, 0, 0., 10., 18.), tr("c", 2, 104, 18., 28., 32.), tr("e", 3, 300, 32., 37., 40.), tr("d", 4, 600, 40., 45., 50.)],
                reads=[rd(["e", "x"], [3, None], 300, 5., 15., 37., True), rd(["d"], [4], 600, 20., 30., 45., False)])


def test_right_plan_passes():
    p = plan(); assert h.check(p) == []
    assert verify_schedule(*h.graph(p)) > 0


def change(f):
    p = copy.deepcopy(plan()); f(p); return p


@pytest.mark.parametrize("name,f", [
    ("home outside", lambda p: p["homes"].__setitem__(1, ("cart", 950, 100, "b"))),
    ("homes overlap", lambda p: p["homes"].__setitem__(2, ("cart", 50, 100, "c"))),
    ("read over a home", lambda p: p["reads"][1].update(to=150)),
    ("page reused early", lambda p: p["reads"][1].update(to=300)),
    ("landing reused early", lambda p: p["transfers"][2].update(start=30.)),
    ("bus twice", lambda p: p["transfers"][1].update(start=9.)),
    ("card twice", lambda p: p["reads"][0].update(end=21.)),
    ("use before landing", lambda p: p["uses"][4].update(first=44.)),
    ("transfer before the read ends", lambda p: p["reads"][1].update(end=41.)),
    ("demand read before the gate", lambda p: p["reads"][1].update(start=19.)),
    ("wrong guess used", lambda p: p["reads"][0].update(names=["x", "e"], uses=[None, 3])),
    ("guess was wrong and the right read is missing", lambda p: p["reads"].pop(1)),
    ("wrong source", lambda p: p["transfers"][1].update(source=0)),
    ("transfer missing", lambda p: p["transfers"].pop(1)),
    ("landing given away before the last use", lambda p: p["transfers"][1].update(released=30.)),
    ("token before still reads the buffer", lambda p: p.update(before=[(300, 200, 6.)])),
])
def test_seeded_error_is_caught(name, f):
    assert h.check(change(f)), name


def test_guessed_transfer():
    """a transfer may run before the need is known only when it is marked as a guess, and its use still waits"""
    def late(p): p["gates"].append((2, 35.)); p["uses"][3].update(gate=1, gate_time=35.)
    p = change(late); assert h.check(p)
    p["transfers"][2]["guess"] = True; assert h.check(p) == []; assert verify_schedule(*h.graph(p)) > 0
    p["uses"][3].update(gate_time=38.); assert h.check(p)


def prepared():
    """the same plan with its preparation on one processor: free where no chain entry lies; each transfer takes a 1 us step to start"""
    p = plan(); w = lambda n, job, us, gate, *pieces: dict(name=n, job=job, us=us, gate_time=gate, pieces=list(pieces))
    for t in p["transfers"][1:]: t["step"] = 1.
    p["transfers"][1].update(start=19.); p["uses"][2].update(first=28.)
    p["cpu"] = dict(chain=[(1., 5.), (10., 14.), (28., 32.), (37., 40.), (45., 50.)], work=[
        w("e read", ("reads", 0), 1., -1e18, (0., 1.)), w("c", ("transfers", 1), 5., -1e18, (5., 8.), (14., 16.)),
        w("d read", ("reads", 1), 1., 20., (20., 21.)), w("e", ("transfers", 2), 3., 20., (22., 25.)), w("d", ("transfers", 3), 2., 20., (32., 34.))])
    p["reads"][1].update(start=21.); return p


def test_preparation_passes():
    p = prepared(); assert h.check(p) == []
    assert verify_schedule(*h.graph(p)) > 0


@pytest.mark.parametrize("name,f", [
    ("during the token's own work", lambda w: w[1].update(pieces=[(5., 8.), (13., 15.)])),
    ("two at once", lambda w: w[3].update(pieces=[(20.5, 23.5)])),
    ("ends after its transfer starts", lambda w: w[4].update(pieces=[(40., 42.)])),
    ("cut short", lambda w: w[3].update(pieces=[(22., 24.)])),
    ("before its gate", lambda w: w[2].update(pieces=[(17., 18.)])),
    ("claims an earlier gate", lambda w: w[3].update(gate_time=5.)),
    ("read without preparation", lambda w: w.pop(2)),
    ("during the step that starts a transfer", lambda w: w[3].update(pieces=[(24., 25.), (30.5, 32.5)])),
])
def test_seeded_preparation_error_is_caught(name, f):
    p = prepared(); f(p["cpu"]["work"]); assert h.check(p), name


def test_shared_graph_refuses_early_reuse():
    p = change(lambda p: p["transfers"][2].update(start=30., end=35.))
    with pytest.raises(ValueError):
        verify_schedule(*h.graph(p))


def test_pack_keeps_guards():
    at, left = h.pack([(k, 100) for k in range(9)], [(0, 1000)], 16, 4); assert not left or len(at) + len(left) == 9
    v = sorted(at.values()); assert all(b - a >= 108 for a, b in zip(v, v[1:])) and all(a % 16 == 0 for a in v)


def test_bound_where_the_answer_is_known():
    pytest.importorskip("ortools")
    things = [h.Thing(0, 10, ("ram", "cart")), h.Thing(1, 10, ("ram", "cart"))]; token = h.Token((h.Use(0, 1., 5.), h.Use(1, 1., 5.)), ())
    f = lambda ram: h.bound(things, [token], ram, 20, 10)["us"]
    assert f(0) == pytest.approx(11) and f(10) == pytest.approx(6) and f(20) == pytest.approx(2)
