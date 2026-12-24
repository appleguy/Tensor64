"""Audit or write one matched Compass comparison on the coordinator.

Run from the installed package. This layer never submits work. Every report
can be regenerated from six verified panel files and the two training receipts.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path

from experiments.compass import ARMS, LOOKS, _bytes, _pin, require, verify_pair
from experiments.compare import compare
from experiments.deployment import verify_install
from experiments.production import WIDTHS, audit, identity_of, read_marker
from n1stack.release import no_links
from training.identity import atomic_write, check_arm


def arms(home, pair):
    require(_pin(pair), "expected 64 lowercase hex digits for the pair ID")
    base = home / "compass" / pair
    verify_pair(base / "ce", home / "pkg")
    states = {side: check_arm(base / side) for side in ARMS}
    require(len({s["run_id"] for s in states.values()}) == len(ARMS), "duplicate runs")
    return states


def destination(home, pair, step):
    require(_pin(pair) and step in LOOKS, "invalid pair or look")
    return home / "runs" / pair / f"look{step}.json"


def result(home, pair, states, release, step):
    """Caller holds both coordinators and has checked the full upstream chains."""
    phase = f"look{step}"
    sources, links, exports, steps = [], {}, {}, {}
    for side, arm in states.items():
        run = home / "runs" / arm["run_id"]
        identity = identity_of(arm)
        marker, links[side] = read_marker(run, phase, identity)
        training, _ = read_marker(run, f"train{step}", identity)
        exports[side] = training["result"]["export_sha256"]
        steps[side] = training["result"]["progress"]
        require(steps[side][1] == step and marker["result"]["progress"] == steps[side],
                "paired receipts do not describe this look")
        for width in WIDTHS:
            sources.append((f"ctrl@{side}", run / phase / f"doc{width}.npz"))
    report = compare("ctrl@ce", sources)
    require(report["progress"] == steps["ce"] == steps["kd1"], "unmatched progress")
    for name, panel in report["panels"].items():
        for side, arm in states.items():
            entry = panel["arms"][f"ctrl@{side}"]
            rec, _ = read_marker(home / "runs" / arm["run_id"], f"{phase}-{name}", identity_of(arm))
            require(entry["run_id"] == arm["run_id"] and entry["variant"] == side and
                    entry["graph_sha256"] == arm["graph_sha"] and
                    entry["binding_sha256"] == arm["binding_sha"] and
                    entry["resolved_sha256"] == arm["resolved_sha"] and
                    entry["checkpoint_sha256"] == exports[side] and
                    entry["score_sha256"] == rec["result"]["score_sha256"],
                    "different arm, score or export in comparison")
    return dict(format=1, pair=pair, step=step, receipts=links, comparison=report,
                execution_sha256=release["execution_sha256"],
                scope="Document NLL only. Routing health, W8 replay and answer quality remain separate.")


def check(home, pair, release, *, target=None, write=False):
    states = arms(home, pair)
    require(target is None or target in LOOKS, "invalid checkpoint")
    require(not write or target is not None, "select a checkpoint before writing")
    seen = []
    with ExitStack() as stack:
        for side in ARMS:
            state = states[side]
            run = home / "runs" / state["run_id"]
            run.mkdir(parents=True, exist_ok=True)
            no_links(run)
            lock = stack.enter_context((run / ".coordinator.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for state in states.values():
            run = home / "runs" / state["run_id"]
            audit(run, identity_of(state), release, f"look{target}" if target else None, compass=True)
        for step in LOOKS:
            out = destination(home, pair, step)
            exists = os.path.lexists(out)
            if not exists and not (target and step <= target):
                continue
            require(seen == LOOKS[:LOOKS.index(step)], "earlier comparison missing")
            body = _bytes(result(home, pair, states, release, step))
            if not exists:
                require(write and step == target, "missing paired comparison")
                out.parent.mkdir(parents=True, exist_ok=True)
                no_links(out.parent)
                atomic_write(out, body)
            no_links(out)
            require(out.read_bytes() == body, "saved matched result changed")
            seen.append(step)
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--target", type=int, choices=LOOKS)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    home = args.home.resolve(strict=True)
    root = home / "pkg"
    require(Path.cwd() == root, "run from the installed package")
    release = verify_install(root, home, compass=True)
    verified = check(home, args.pair, release, target=args.target, write=args.write)
    print(json.dumps({"pair":args.pair, "verified":verified}))


if __name__ == "__main__":
    main()
