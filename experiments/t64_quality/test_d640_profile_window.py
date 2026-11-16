"""CPU coverage for the D640 torch-profiler window (resumes must still capture).

`--torch-profile-dir` used to fire only when the absolute optimizer step equalled `--torch-profile-step`,
so every resumed run (start_step > 20) silently wrote no trace. The window is now relative to this
process's first step; this checks the arithmetic and the start/stop conditions the training loop uses.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality.train_t64cs_d640 import profile_steps


def test_first_run_and_resume_windows():
    first = profile_steps(0, 20, 1)
    assert (first.start, first.stop) == (20, 21)
    resumed = profile_steps(20000, 20, 1)
    assert (resumed.start, resumed.stop) == (20020, 20021), "a resume must still profile"
    multi = profile_steps(7632, 5, 3)
    assert list(multi) == [7637, 7638, 7639]


def test_loop_conditions_fire_once():
    w = profile_steps(15264, 2, 1)
    started = [s for s in range(15264, 15270) if s == w.start]
    stopped = [s for s in range(15264, 15270) if s + 1 == w.stop]
    assert started == [15266] and stopped == [15266]
    assert w.start not in range(15264, 15266), "step 15264/15265 must not start the profiler"


def test_rejects_bad_window():
    for args in ((-1, 1), (0, 0)):
        try:
            profile_steps(0, *args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {args}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
