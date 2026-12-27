"""Read a stage's complete update history from its pinned prefix and local rows."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .identity import atomic_json


def _binding(trace):
    return trace.with_suffix(".parent.json")


def _regular(path):
    if path.resolve() != path.absolute() or not path.is_file():
        raise RuntimeError(f"missing or linked trace: {path}")


def _parent(trace):
    path = _binding(trace)
    if not (path.exists() or path.is_symlink()):
        return None
    _regular(path)
    record = json.loads(path.read_bytes())
    parent, step = Path(record["trace"]), record["step"]
    if not parent.is_absolute() or type(step) is not int or step <= 0:
        raise RuntimeError(f"invalid trace parent: {path}")
    return parent, step, record["sha256"]


def local_start(trace):
    record = _parent(Path(trace))
    return record[1] if record else 0


def _segment(trace, start, stop, *, exact=False):
    if start == stop and not (trace.exists() or trace.is_symlink()) and not exact:
        return
    _regular(trace)
    with trace.open("rb") as stream:
        for step in range(start + 1, stop + 1):
            line = stream.readline()
            if not line.endswith(b"\n") or json.loads(line)["step"] != step:
                raise RuntimeError(f"trace order: {trace}, expected update {step}")
            yield line
        if exact:
            if stream.read(1):
                raise RuntimeError("trace beyond checkpoint")
            os.fsync(stream.fileno())


def lines(trace, stop, *, exact=False):
    """Yield original JSONL bytes, including the prefix, bounded by physical step."""
    if stop < 0:
        raise ValueError("trace stop must be nonnegative")
    trace = Path(trace).absolute()
    chain = []
    seen = set()
    local = trace
    while record := _parent(local):
        if local in seen:
            raise RuntimeError("cycle in trace parents")
        seen.add(local)
        chain.append(record)
        local = record[0]

    # Verify each complete binding before exposing even a short read. Keep
    # the bytes we checked so a second read cannot pick up a later rewrite.
    prefix = []
    for parent, bound, expected in reversed(chain):
        if bound < len(prefix):
            del prefix[bound:]  # branch before the parent's first local row
        else:
            prefix.extend(_segment(parent, len(prefix), bound))
        if _digest(prefix) != expected:
            raise RuntimeError(f"trace parent differs from the pinned prefix: {parent}")
    start = len(prefix)
    del prefix[stop:]
    yield from prefix
    del prefix
    if stop >= start:
        yield from _segment(trace, start, stop, exact=exact)


def _digest(rows):
    with subprocess.Popen(["zhash", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            proc.stdin.writelines(rows)
        finally:
            proc.stdin.close()
        result = proc.stdout.read()
        if proc.wait():
            raise RuntimeError("zhash failed to digest the trace")
    return result.split()[0].decode("ascii")


def digest(trace, step, *, saving=False):
    return _digest(lines(trace, step, exact=saving))


def bind(trace, parent, step):
    """Pin the existing prefix. Repeating the same binding after a crash is safe."""
    trace, parent = Path(trace).absolute(), Path(parent).absolute()
    if trace == parent or step <= 0:
        raise ValueError("expected a distinct parent trace and positive stop")
    record = parent, step, digest(parent, step)
    old = _parent(trace)
    if old is not None:
        if old != record:
            raise RuntimeError("trace parent changed")
        return
    if trace.is_symlink() or (trace.exists() and trace.stat().st_size):
        raise RuntimeError("cannot bind an existing trace with local rows")
    atomic_json(_binding(trace), dict(trace=str(parent), step=step, sha256=record[2]))


def trim(trace, step):
    """Validate the pinned prefix and discard only the local uncommitted suffix."""
    trace = Path(trace)
    record = _parent(trace)
    start = 0
    if record:
        parent, start, expected = record
        if step < start or digest(parent, start) != expected:
            raise RuntimeError("trace parent differs from the pinned prefix")
    keep = sum(map(len, _segment(trace, start, step)))
    if trace.exists():
        with trace.open("r+b") as stream:
            stream.truncate(keep)
            os.fsync(stream.fileno())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("bind", "read", "digest"))
    parser.add_argument("trace", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    if args.action == "bind":
        if args.parent is None:
            parser.error("bind requires --parent")
        bind(args.trace, args.parent, args.step)
    elif args.action == "read":
        for row in lines(args.trace, args.step):
            sys.stdout.buffer.write(row)
    else:
        print(digest(args.trace, args.step))
