"""Package or verify an offline N1 v1 graph release."""

import argparse
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

from . import CONTRACT_VERSION
from .graph import arm_of
from .manifest import _SOURCE_SHA256

ARMS = ("ctrl", "keep8", "passbias")
FILES = {"report.json", *(f"{arm}.keras.json" for arm in ARMS)}
MANIFEST = "SHA256SUMS"
SOURCE_SIDECARS = {"forward.json", "planner.json", "problem.json", "resolved.json", "all-live.json"}
PRIVATE_PATH = re.compile(r"(?i)(?:file:|(?:^|[\s=:'\"(])(?:/|~/|\.{1,2}/|[a-z]:[/\\]|\\\\))")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def require_hex(value, length, label):
    require(isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value),
            f"invalid {label}")


def no_links(path):
    for part in (*reversed(path.parents), path):
        require(not part.is_symlink(), "symbolic links are forbidden in release paths")


def require_regular(path):
    metadata = path.lstat()
    require(stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1,
            f"{path.name} must be a regular file without links")


def read_file(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
        metadata = os.fstat(source.fileno())
        require(stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1,
                f"{path.name} must be a regular file without links")
        return source.read()


def directory(path):
    no_links(path)
    require(path.is_dir(), "expected a directory")
    return {entry.name for entry in path.iterdir()}


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON field")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError("nonfinite JSON value")


def load_public(payload):
    obj = json.loads(payload, object_pairs_hook=strict_object, parse_constant=reject_constant)

    def scan(node):
        if isinstance(node, str):
            require(not PRIVATE_PATH.search(node), "private filesystem path in release evidence")
        elif isinstance(node, dict):
            for key, value in node.items():
                scan(key)
                scan(value)
        elif isinstance(node, list):
            for item in node:
                scan(item)

    scan(obj)
    return obj


def validate(payloads):
    require(set(payloads) == FILES, "unknown or missing release artifacts")
    report = load_public(payloads["report.json"])
    require(set(report) == {"arms", "contract", "scope"} and
            type(report["contract"]) is int and report["contract"] == CONTRACT_VERSION,
            "unexpected report contract")
    rows = report["arms"]
    require(isinstance(rows, dict) and set(rows) == set(ARMS), "unexpected report arm set")
    for arm in ARMS:
        raw = payloads[f"{arm}.keras.json"]
        load_public(raw)
        require(arm_of(raw.decode()) == arm, f"wrong graph arm for {arm}")
        row = rows[arm]
        require(set(row) == {"commit", "declared_trainer_commit", "data_sha", "forward",
                             "graph_sha", "planner", "run_id"}, f"unexpected receipt fields for {arm}")
        for field in ("commit", "declared_trainer_commit"):
            require_hex(row[field], 40, f"{arm} {field}")
        for field in ("data_sha", "graph_sha", "run_id"):
            require_hex(row[field], 64, f"{arm} {field}")
        require(row["graph_sha"] == digest(raw), f"graph hash mismatch for {arm}")
        planner, forward = row["planner"], row["forward"]
        for receipt in (planner, forward):
            require(receipt["arm"] == arm and all(receipt[key] == row[key]
                    for key in ("run_id", "graph_sha")), f"mixed receipts for {arm}")
        require_hex(planner["problem_sha"], 64, f"{arm} problem hash")
        statuses = {"ctrl": "exact_m19_replay", "keep8": "keep_candidate",
                    "passbias": "pass_bias_unpriced"}
        require(planner["status"] == statuses[arm] and planner["timing_qualified"] is False,
                f"unexpected planning scope for {arm}")
        require(forward["reference"] == _SOURCE_SHA256 and forward["sites"] == 15
                and forward["routes"] == 59040
                and forward["engines"] == ["reference", "fx", "keras"]
                and forward["parameters"] == 388797440 + 2560 * (arm == "passbias"),
                f"incomplete forward receipt for {arm}")
        hashes = forward["equal_hashes"]
        require(set(hashes) == {"logits", "counts", "ordered_experts", "retained_mass",
                                "entropy", "margin"}, f"missing forward hashes for {arm}")
        for value in hashes.values():
            require_hex(value, 64, f"{arm} forward evidence hash")
        backward = forward["backward"]
        require(isinstance(backward, dict) and
                set(backward) == {"gradient_sha", "parameters", "targets", "touched_rows"} and
                backward["parameters"] == 113 + (arm == "passbias") and
                backward["targets"] == 121 and type(backward["touched_rows"]) is int and
                backward["touched_rows"] > 0, f"incomplete backward receipt for {arm}")
        require_hex(backward["gradient_sha"], 64, f"{arm} gradient hash")
        full = forward["all_live"]
        require(full["case"] == "all_live" and full["mask"] == [128, 0]
                and full["routes"] == 61440 and full["live_tokens"] == 128
                and full["target_count"] == 127 and full["backward"]["targets"] == 127
                and full["backward"]["parameters"] == backward["parameters"]
                and full["backward"]["touched_rows"] > 0
                and set(full["equal_hashes"]) == set(hashes)
                and all(full[key] == forward[key] for key in ("arm", "graph_sha", "run_id",
                    "reference", "parameters", "engines", "sites", "tile", "torch", "python", "keras")),
                f"incomplete all-live receipt for {arm}")
        require_hex(full["backward"]["gradient_sha"], 64, f"{arm} all-live gradient hash")
        for value in full["equal_hashes"].values():
            require_hex(value, 64, f"{arm} all-live forward evidence hash")
    for key in ("commit", "data_sha"):
        require(len({row[key] for row in rows.values()}) == 1, f"mixed study {key}")
    for key in ("graph_sha", "run_id"):
        require(len({row[key] for row in rows.values()}) == len(ARMS), f"duplicate {key}")


def checksums(payloads):
    return "".join(f"{digest(payloads[name])}  {name}\n" for name in sorted(FILES)).encode("ascii")


def verify(folder):
    """Verify standalone release bytes and return the four evidence payloads."""
    require(directory(folder) == FILES | {MANIFEST}, "unknown or missing release files")
    payloads = {name: read_file(folder / name) for name in FILES}
    require(read_file(folder / MANIFEST) == checksums(payloads), "release checksum mismatch")
    validate(payloads)
    return payloads


def source_payloads(source):
    require(directory(source) == {*ARMS, "report.json"}, "unknown or missing source artifacts")
    payloads = {"report.json": read_file(source / "report.json")}
    for arm in ARMS:
        folder = source / arm
        names = directory(folder)
        require("model.keras.json" in names and names <= SOURCE_SIDECARS | {"model.keras.json"},
                f"unknown or missing source files for {arm}")
        for name in names & SOURCE_SIDECARS:
            require_regular(folder / name)
        payloads[f"{arm}.keras.json"] = read_file(folder / "model.keras.json")
    validate(payloads)
    return payloads


def rename_exclusive(source, dest):
    """Publish the complete directory with an atomic, no-replace rename."""
    libc = ctypes.CDLL(None, use_errno=True)
    source_name, dest_name = os.fsencode(source), os.fsencode(dest)
    if sys.platform == "darwin":
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        result = rename(source_name, dest_name, 4)  # RENAME_EXCL
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                           ctypes.c_char_p, ctypes.c_uint]
        result = rename(-100, source_name, -100, dest_name, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOSYS, "atomic no-replace directory rename unavailable")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def create(source, out):
    """Create the release and return True, or verify an identical rerun and return False."""
    payloads = source_payloads(source)
    no_links(out)
    source_root, destination = source.resolve(), out.resolve()
    require(destination != source_root and source_root not in destination.parents,
            "release destination must be outside source")
    require(destination.parent.is_dir(), "release destination parent must exist")
    if destination.exists():
        require(verify(destination) == payloads, "existing release differs; refusing replacement")
        return False
    with tempfile.TemporaryDirectory(prefix=".n1-release-", dir=destination.parent) as staging:
        staging = Path(staging)
        for name, body in {**payloads, MANIFEST: checksums(payloads)}.items():
            (staging / name).write_bytes(body)
        try:
            rename_exclusive(staging, destination)
        except FileExistsError:
            require(verify(destination) == payloads, "existing release differs; refusing replacement")
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="verify --out without any source")
    args = parser.parse_args()
    if args.verify == (args.source is not None):
        parser.error("provide --source for creation, or --verify for standalone verification")
    try:
        if args.verify:
            verify(args.out)
            print("Verified N1 v1 release")
        else:
            print("Created N1 v1 release" if create(args.source, args.out)
                  else "Verified existing identical N1 v1 release")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Release validation failed: {exc}\n")


if __name__ == "__main__":
    main()
