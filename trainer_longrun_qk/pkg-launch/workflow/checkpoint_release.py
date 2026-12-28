"""Resolve a checkpoint-compatible T1 release from the published main branch.

The scheduler requests one immutable bundle, even if main advances during a
lookup. Nothing is imported from the trainer or read from its working tree.
"""
import argparse
import ast
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = "trainer_longrun_qk/pkg-launch/experiments/"
TRAINER = EXPERIMENTS + "t1.py"
ENGINE = EXPERIMENTS + "v6_throughput.py"
ATTENTION = EXPERIMENTS + "t1_varlen.py"
CONTRACT = ("ENGINE", "PYRA", "MANIFEST", "SOURCE", "COMPASS", "WIKI",
            "WIKI_MANIFEST", "ROWS", "HOLD", "LENGTH", "MICRO", "SEED",
            "RECIPE", "LAYER_RECIPE")


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT),
                                    *args], timeout=5)


def digest(data):
    result = subprocess.check_output(["zhash", "-"], input=data, timeout=3)
    value = result.decode("ascii").split()[0]
    if not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("invalid zhash output")
    return value


def inspect_trainer(source):
    tree = ast.parse(source)
    fields = {stmt.targets[0].id: stmt.value for stmt in tree.body
              if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
              and isinstance(stmt.targets[0], ast.Name)}
    # Compare declarations without executing trainer code on the controller.
    # Runtime restore also checks actual recipe, optimizer, held data and cursor.
    contract = tuple(ast.dump(fields[name]) for name in CONTRACT)
    return contract, ast.literal_eval(fields["ENGINE"]), ast.literal_eval(fields["VARLEN"])


def bundle(rev, source, engine_hash, attention_hash):
    for name, expected in ((ENGINE, engine_hash), (ATTENTION, attention_hash)):
        payload = git("show", rev + ":" + name)
        if digest(payload) != expected:
            raise ValueError("mismatched dependency " + name)
    return rev, digest(source), rev, engine_hash, rev, attention_hash


def resolve(current):
    if not re.fullmatch("[a-f0-9]{40}", current):
        raise ValueError("expected a full Git commit")
    tip = git("rev-parse", "--verify", "refs/remotes/origin/main^{commit}").decode().strip()
    git("merge-base", "--is-ancestor", current, tip)
    active = git("show", current + ":" + TRAINER)
    contract, engine, attention = inspect_trainer(active)
    history = git("rev-list", "--first-parent", current + ".." + tip,
                  "--", TRAINER).decode().splitlines()
    for rev in history:
        try:
            source = git("show", rev + ":" + TRAINER)
            if source == active:
                break
            candidate, e, a = inspect_trainer(source)
            if candidate != contract:
                raise ValueError("training contract changed")
            if b"T1_CHECK_RELEASE" in active and b"T1_CHECK_RELEASE" not in source:
                raise ValueError("checkpoint hook removed")
            return bundle(rev, source, e, a)
        except (ValueError, KeyError, SyntaxError, subprocess.CalledProcessError) as exc:
            print("Skipping", rev, str(exc), file=sys.stderr)
    return bundle(current, active, engine, attention)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["t1"])
    parser.add_argument("--current", required=True)
    args = parser.parse_args()
    try:
        print(*resolve(args.current))
    except (ValueError, KeyError, OSError, SyntaxError, subprocess.SubprocessError) as exc:
        print("Retain current trainer:", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
