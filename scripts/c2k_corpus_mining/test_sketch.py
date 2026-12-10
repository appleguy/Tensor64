"""Regression for EOS boundaries, sparse inputs and inherited/within-run duplicates."""
import sys
import tempfile
from pathlib import Path

import numpy as np

from sketch import Sketch, build, library
import json


def check(so):
    rng = np.random.default_rng(124)
    old, new = rng.integers(1, 2048, size=(2, 2048), dtype=np.uint16)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for role, ids in (("train", old), ("val", [0])):
            np.asarray(ids, dtype="<u2").tofile(root / (role + ".bin"))
        (root / "meta-test.json").write_text(json.dumps(
            dict(train_file="train.bin", train_tokens=len(old),
                 val_file="val.bin", val_tokens=1, eos=0)))
        lib = library(so)
        build(root, root, lib, 20)
        sketch = Sketch(root, lib)
        n, base, total = sketch.score(old[17:1517])
        assert n >= 50 and base == total == n
        near = old.copy()
        near[::100] = 100
        n, base, _ = sketch.score(near)
        assert base >= .8 * n
        assert sketch.score(np.tile([1, 2, 3, 4, 5, 6, 7, 0], 300)) == (0, 0, 0)
        n, base, total = sketch.score(new)
        assert n >= 50 and total < n * .1
        n, base, total = sketch.score(new[2:-4])
        assert total == n and base < n * .1
    print("PASS: reference containment, edited duplicate, EOS reset, novel admission and recapture")


if __name__ == "__main__":
    check(sys.argv[1])
