#!/usr/bin/env python3
"""G6/G7 verifier for b-tx1ci: real-checkpoint cache resume + position invariant.

Written BEFORE branch A's artifact exists, on purpose: the receipt schema was
published to the producer (gc-wisp-vinx4t) and this file encodes the same
requirements, so the artifact cannot define its own pass criteria. It reads
receipts only - it imports no lane code, no NumPy, no torch - and recomputes
every hash it is given.

What it does NOT do: it cannot prove the producer really used a fresh process,
or that the continuation token list was measured rather than typed. Those are
producer claims. What it can do, and does, is make them checkable and
inconsistent: pids, blob sha, per-array byte hashes, token-list agreement
between two independently recorded lists, and fail-closed behaviour recorded
with an exception type. Mismatch anywhere is a hard failure.

Usage:
  python3 pebble25_resume_check.py [RUN_DIR] [--require-invariant]

RUN_DIR defaults to the newest web-runs/t64-pebble-cache-resume-* directory.
--require-invariant additionally demands branch B's POSITION_INVARIANT_RECEIPT.json,
which does not exist until n64-console joins after b-vm8u5.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

WEB = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs")
FAILS: list[str] = []
CHECKED: list[str] = []

VARIANTS = {"25M": "6bf534a800165b6b79e1951a1cf743080f13268c81d0e58957b01d3a28188038",
            "10M": "0d51db7dc009f60c0779be502166679d478a58a28aee414e8df2f2e1e035ee89"}


def fail(name: str, msg: str) -> None:
    FAILS.append(f"{name}: {msg}")
    print(f"FAIL {name}: {msg}")


def ok(name: str, extra: str = "") -> None:
    CHECKED.append(name)
    print(f"PASS {name}" + (f" - {extra}" if extra else ""))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dtype_width(name: str) -> int:
    """Itemsize in bytes for a numpy-style dtype string such as '<f8' or '|u1'.

    Fix 2026-11-24T14:5xZ: this check previously passed the dtype to
    struct.calcsize(), which cannot parse numpy dtype strings, so every array
    in the per-variant receipt schema failed on a bug in this verifier, not in
    the producer. The structural check is unchanged in intent: bytes must equal
    product(shape) * itemsize. It is not a numerical gate either way.
    """
    t = str(name).strip()
    if t[:1] in "<>=|":
        t = t[1:]
    if len(t) < 2 or t[0] not in "fiub":
        raise ValueError(name)
    if not t[1:].isdigit():
        raise ValueError(name)
    return 1 if t[0] == "b" else int(t[1:])


def newest_run_dir() -> Path | None:
    cands = sorted(WEB.glob("t64-pebble*cache*"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def check_variant(run: Path, variant: str, receipt: dict) -> None:
    tag = f"{variant} resume"
    expected_ckpt = VARIANTS[variant]
    if receipt.get("checkpoint_sha256") != expected_ckpt:
        fail(tag, f"checkpoint {receipt.get('checkpoint_sha256')} != {expected_ckpt}")
        return

    blob = receipt.get("blob") or {}
    blob_path = run / str(blob.get("path", ""))
    if not blob.get("path") or not blob_path.is_file():
        fail(tag, f"blob missing: {blob.get('path')!r}")
        return
    got = sha(blob_path)
    if got != blob.get("sha256"):
        fail(tag, f"blob sha {got[:12]} != recorded {str(blob.get('sha256'))[:12]}")
        return
    if blob.get("bytes") != blob_path.stat().st_size:
        fail(tag, "blob byte count disagrees with the file")
        return

    procs = (receipt.get("produce_pid"), receipt.get("restore_pid"))
    if not all(isinstance(p, int) and p > 0 for p in procs):
        fail(tag, f"pids not recorded: {procs}")
        return
    if procs[0] == procs[1]:
        fail(tag, "produce_pid == restore_pid; a same-process round trip is not a resume")
        return

    restore = receipt.get("restore") or {}
    if restore.get("fresh_process") is not True:
        fail(tag, "restore.fresh_process is not true")
    if restore.get("bitwise_equal") is not True:
        fail(tag, "restore.bitwise_equal is not true (G6 has no tolerance)")
    if restore.get("max_abs_diff") != 0.0:
        fail(tag, f"restore.max_abs_diff {restore.get('max_abs_diff')!r} != 0.0")

    arrays = receipt.get("arrays") or []
    if len(arrays) < 8:
        fail(tag, f"only {len(arrays)} arrays described; every persistent buffer is required")
    names = {a.get("name") for a in arrays}
    for required in ("blocks.0.ssm", "blocks.0.conv"):
        if required not in names:
            fail(tag, f"array {required} absent")
    for a in arrays:
        for key in ("name", "dtype", "shape", "bytes", "sha256"):
            if key not in a:
                fail(tag, f"array {a.get('name')!r} lacks {key}")
                break
        else:
            nbytes = int(a["bytes"])
            elems = 1
            for d in a["shape"]:
                elems *= int(d)
            try:
                width = dtype_width(a["dtype"])
            except ValueError:
                fail(tag, f"array {a['name']} has unparsable dtype {a['dtype']!r}")
                continue
            if nbytes != elems * width:
                fail(tag, f"array {a['name']} bytes {nbytes} != {elems} x {width}")

    cont = receipt.get("continuation") or {}
    ids = cont.get("token_ids")
    ref = cont.get("uninterrupted_token_ids")
    if cont.get("steps") != 8:
        fail(tag, f"continuation.steps {cont.get('steps')} != 8")
    if not (isinstance(ids, list) and isinstance(ref, list)):
        fail(tag, "continuation token lists not both recorded")
    else:
        if len(ids) != 8 or len(ref) != 8:
            fail(tag, f"continuation lengths {len(ids)}/{len(ref)} != 8")
        if ids != ref:
            fail(tag, "restored continuation differs from the uninterrupted one")
        if cont.get("matches_uninterrupted") is not True:
            fail(tag, "matches_uninterrupted flag is not true")
        if len(set(ids)) < 3:
            fail(tag, f"continuation is degenerate: {ids}")

    fc = receipt.get("blob_fail_closed") or {}
    for key in ("truncated_rejected", "wrong_dtype_rejected"):
        if fc.get(key) is not True:
            fail(tag, f"blob_fail_closed.{key} is not true")

    scope = (receipt.get("scope") or "").lower()
    if "no timing" not in scope and "no n64" not in scope:
        fail(tag, "receipt does not disclaim N64/timing")

    # Byte accounting: the declared cache must equal the sum of the arrays it
    # claims to describe, so a receipt cannot silently omit a buffer.
    nbytes = sum(int(a.get("bytes") or 0) for a in arrays)
    if receipt.get("array_count") is not None and receipt["array_count"] != len(arrays):
        fail(tag, f"array_count {receipt['array_count']} != {len(arrays)} arrays")
    if receipt.get("cache_bytes") is not None and receipt["cache_bytes"] != nbytes:
        fail(tag, f"cache_bytes {receipt['cache_bytes']} != array sum {nbytes}")
    lg = (receipt.get("continuation") or {}).get("last_logits") or {}
    if receipt.get("continuation_bytes") is not None and \
            receipt["continuation_bytes"] != int(lg.get("bytes") or 0):
        fail(tag, "continuation_bytes disagrees with the recorded terminal logits")

    # Positions: the primary block may delegate this to the evidence artifact,
    # but it must be recorded somewhere for this cut and must be all-equal-cut.
    cut = receipt.get("cut_position")
    pos = receipt.get("positions")
    if pos is None:
        art = run / "evidence" / "restore" / f"{variant}_cut{cut}.json"
        if art.is_file():
            pos = json.loads(art.read_text()).get("positions")
    if isinstance(pos, dict):
        flat = [int(v) for d in pos.values() if isinstance(d, dict) for v in d.values()]
        if pos.get("all_equal_cut") is not True or not flat or any(p != cut for p in flat):
            fail(tag, f"restored positions are not all {cut}: {pos}")
    else:
        fail(tag, "no position record for the primary cut (receipt or evidence/restore)")

    if not any(f.startswith(tag) for f in FAILS):
        ok(tag, f"{len(arrays)} arrays, blob {blob['sha256'][:12]}, pids "
                f"{procs[0]}->{procs[1]}, continuation {ids}")


def check_case(run: Path, case: dict) -> None:
    """Verify one case of the producer's single-file receipt shape.

    This shape was not the one I published, so every requirement is re-imposed
    here explicitly instead of being assumed: fresh process, bitwise arrays,
    8/8 identical tokens, per-array byte counts, and a blob whose recorded sha
    matches the file on disk.
    """
    variant = case.get("variant")
    tag = f"{variant} cut{case.get('cut_position')}"
    blob = case.get("blob") or {}
    rel = str(blob.get("path", ""))
    # The producer stores its payload under evidence/ and writes paths relative
    # to that directory. Accept the literal path first, then evidence/<path>;
    # whichever is used must still hash to the recorded sha.
    cand = [run / rel, run / "evidence" / rel]
    blob_path = next((p for p in cand if p.is_file()), None)
    if not rel or blob_path is None:
        fail(tag, f"blob missing: {rel!r}")
        return
    got = sha(blob_path)
    if got != blob.get("sha256"):
        fail(tag, f"blob sha {got[:12]} != recorded {str(blob.get('sha256'))[:12]}")
        return
    if blob.get("bytes") is not None and blob["bytes"] != blob_path.stat().st_size:
        fail(tag, "blob byte count disagrees with the file")

    restore = case.get("restore") or {}
    build_pid, pid = restore.get("build_pid"), restore.get("pid")
    if not all(isinstance(p, int) and p > 0 for p in (build_pid, pid)):
        fail(tag, f"pids not recorded: {build_pid}, {pid}")
        return
    if build_pid == pid:
        fail(tag, "restore pid equals build pid; a same-process round trip is not a resume")
    if restore.get("pids_differ") is not True:
        fail(tag, "restore.pids_differ is not true")
    if restore.get("status") != "PASS":
        fail(tag, f"restore.status {restore.get('status')!r} is not PASS")

    arrays = case.get("arrays") or []
    if len(arrays) < 8:
        fail(tag, f"only {len(arrays)} arrays described")
    if case.get("array_count") not in (None, len(arrays)):
        fail(tag, f"array_count {case.get('array_count')} != {len(arrays)} described")
    names = {a.get("name") for a in arrays}
    for required in ("L0.conv", "L0.ssm"):
        if required not in names:
            fail(tag, f"array {required} absent")
    for a in arrays:
        for key in ("name", "dtype", "shape", "sha256"):
            if key not in a:
                fail(tag, f"array {a.get('name')!r} lacks {key}")
                break
        else:
            if a.get("bitwise_equal") is not True:
                fail(tag, f"array {a['name']} is not bitwise equal")
            if a.get("bytes") is not None:
                elems = 1
                for d in a["shape"]:
                    elems *= int(d)
                try:
                    width = dtype_width(a["dtype"])
                except ValueError:
                    fail(tag, f"array {a['name']} dtype {a['dtype']!r} unparsable")
                    continue
                if int(a["bytes"]) != elems * width:
                    fail(tag, f"array {a['name']} bytes {a['bytes']} != {elems}x{width}")

    base = case.get("baseline_tokens")
    res = restore.get("tokens")
    if not (isinstance(base, list) and isinstance(res, list)):
        fail(tag, "baseline and restored token lists not both recorded")
    else:
        if len(base) != 8 or len(res) != 8:
            fail(tag, f"token counts {len(base)}/{len(res)} != 8")
        if base != res:
            fail(tag, f"restored tokens {res} != baseline {base}")
        if len(set(res)) < 3:
            fail(tag, f"continuation is degenerate: {res}")
        if restore.get("tokens_equal") is not True:
            fail(tag, "restore.tokens_equal is not true")
        bsha = case.get("baseline_tokens_sha256_int32le")
        if bsha:
            h = hashlib.sha256()
            for t in base:
                h.update(int(t).to_bytes(4, "little", signed=True))
            if h.hexdigest() != bsha:
                fail(tag, "baseline token sha does not match the baseline list")

    pos = case.get("positions") or {}
    if pos.get("all_equal_cut") is not True:
        fail(tag, "restored positions are not all equal to the cut position")

    if not any(f.startswith(tag) for f in FAILS):
        ok(tag, f"{len(arrays)} arrays bitwise, blob {blob['sha256'][:12]}, "
                f"pids {build_pid}->{pid}, tokens {res}")


def check_single_file(run: Path, d: dict) -> int:
    if d.get("bead") != "b-tx1ci":
        fail("receipt", f"bead {d.get('bead')!r} is not b-tx1ci")
    if not str(d.get("branch", "")).startswith("A"):
        fail("receipt", f"branch {d.get('branch')!r} is not A")
    scope = (d.get("scope") or "").lower()
    if "no n64" not in scope and "timing claim" not in scope:
        fail("receipt", "receipt does not disclaim N64/timing")
    cases = d.get("cases") or []
    seen = 0
    for variant in VARIANTS:
        mine = [c for c in cases if c.get("variant") == variant]
        if not mine:
            fail(variant, "no case for this variant")
            continue
        seen += 1
        for c in mine:
            check_case(run, c)
    tamper = d.get("tamper") or {}
    tc = tamper.get("cases") or []
    if not tc:
        fail("tamper", "no fail-closed tamper cases recorded")
    for c in tc:
        if c.get("rejected") is not True:
            fail("tamper", f"{c.get('case')} was not rejected")
        if not c.get("error"):
            fail("tamper", f"{c.get('case')} rejected without a recorded error")
    if not any(f.startswith("tamper") for f in FAILS):
        ok("tamper", f"{len(tc)} corruptions rejected with recorded errors")
    g6 = d.get("gate_g6") or {}
    if g6.get("all_pass") is not True:
        fail("gate_g6", "producer gate_g6.all_pass is not true")
    if g6.get("steps") != 8:
        fail("gate_g6", f"steps {g6.get('steps')} != 8")
    return seen


INVARIANT_LOCATIONS = ("POSITION_INVARIANT_RECEIPT.json",
                       "b-position-invariant/INVARIANT_RECEIPT.json")
BRANCH_A_MODULES = ("cache_blob", "restore_check", "make_snapshot", "make_receipt",
                    "check_receipt")
REQUIRED_CUTS = {("25M", 64), ("25M", 96), ("10M", 64), ("10M", 96)}


def _a_receipt(run: Path, variant: str) -> dict | None:
    p = run / f"RESUME_RECEIPT_{variant}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def _a_cut_block(a: dict, cut: int) -> dict:
    if a.get("primary_cut_position") == cut:
        return {"blob": a["blob"], "continuation": a["continuation"], "cut": cut}
    for e in a.get("extra_cuts") or []:
        if e.get("cut_position") == cut:
            return {"blob": e["blob"], "continuation": e["continuation"], "cut": cut}
    raise KeyError(f"cut {cut} absent from branch A receipt")


def check_invariant(run: Path) -> None:
    """G7: branch B recomputed the blob contract and built a cross-layer position
    invariant. Two schemas were possible - the one I published to the producer and
    the one they shipped - so both paths are accepted, but only these two, and the
    substance is checked here, not the producer's `all_pass` flag.

    Everything below is recomputed or re-derived by this file: blob bytes are
    hashed from disk, branch A's manifest is re-verified with shasum, branch B's
    restored hashes are tied to branch A's recorded hashes, and the independence
    claim is checked by reading branch B's own import lines.
    """
    path = next((run / p for p in INVARIANT_LOCATIONS if (run / p).is_file()), None)
    if path is None:
        fail("position invariant", f"missing any of {list(INVARIANT_LOCATIONS)}")
        return
    d = json.loads(path.read_text())
    tag = f"position invariant ({path.relative_to(run)})"

    if str(d.get("schema", "")).startswith("t64.pebble.cache.position_invariant"):
        ok("position invariant schema", d["schema"])
    else:
        fail("position invariant schema", f"unrecognised {d.get('schema')!r}")
    if d.get("branch") != "B":
        fail("position invariant", f"branch {d.get('branch')!r} is not B")

    # --- 1. the four (variant, cut) cases, cross-checked against branch A's bytes
    cases = d.get("cases") or []
    seen = {(c.get("variant"), c.get("cut")) for c in cases}
    if seen != REQUIRED_CUTS:
        fail("invariant cases", f"cases {sorted(seen)} != {sorted(REQUIRED_CUTS)}")
    for c in cases:
        tag = f"invariant {c.get('variant')} cut{c.get('cut')}"
        if c.get("arrays_verified") != 17 or c.get("witness_files_hash_ok") != 17:
            fail(tag, f"arrays {c.get('arrays_verified')}/{c.get('witness_files_hash_ok')} != 17/17")
        if c.get("witness_mismatches") != 0:
            fail(tag, f"{c.get('witness_mismatches')} witness mismatches")
        inv = c.get("invariant") or {}
        if inv.get("consistent") is not True or inv.get("distinct_values") != [c.get("cut")]:
            fail(tag, f"invariant not single-valued at the cut: {inv}")
        if c.get("replay_logit_hashes_match") is not True:
            fail(tag, "replayed per-step logit hashes do not match")
        if len(c.get("replay_tokens") or []) != 8:
            fail(tag, f"{len(c.get('replay_tokens') or [])} replay tokens != 8")

        blob = run / "evidence" / "blobs" / f"{str(c.get('variant')).lower()}_cut{c.get('cut')}.pblc"
        if not blob.is_file():
            fail(tag, f"blob {blob.name} absent, recorded hash is unbound")
        elif hashlib.sha256(blob.read_bytes()).hexdigest() != c.get("file_sha256"):
            fail(tag, f"blob {blob.name} hashes differently from the receipt")

        a = _a_receipt(run, str(c.get("variant")))
        if a is None:
            fail(tag, "branch A receipt for this variant is absent, nothing to agree with")
            continue
        try:
            ac = _a_cut_block(a, int(c["cut"]))
        except KeyError as exc:
            fail(tag, str(exc))
            continue
        if c.get("file_sha256") != (ac["blob"] or {}).get("sha256"):
            fail(tag, "blob sha disagrees with branch A's record of the same file")
        if c.get("replay_tokens") != ac["continuation"].get("token_ids"):
            fail(tag, "replayed token ids differ from the continuation branch A recorded")
        if c.get("logits_at_cut_sha256") != (ac["continuation"].get("last_logits") or {}).get("sha256"):
            fail(tag, "restored cut logits hash differs from branch A's recorded hash")
    if not any(f.startswith("invariant") for f in FAILS):
        ok("invariant cases", "4/4 blobs, 17/17 arrays, tokens and logit hashes agree with branch A")

    # --- 2. position-only controls: the trap is that logits do NOT move
    po = (d.get("controls") or {}).get("position_only") or []
    if len(po) < 4:
        fail("position controls", f"{len(po)} position-only controls, 4 required")
    single_layer = 0
    for c in po:
        tag = f"position control {c.get('case')}"
        if c.get("invariant_fired") is not True:
            fail(tag, "invariant did not fire on a position-only corruption")
        if (c.get("strict_reader") or {}).get("rejected") is not True:
            fail(tag, "strict reader accepted a position-corrupted blob")
        elif not (c.get("strict_reader") or {}).get("error"):
            fail(tag, "strict reader rejected without an error message")
        if c.get("logits_bitwise_unchanged") is not True:
            fail(tag, "logits changed, so the trap was not reproduced")
        if c.get("tokens_unchanged") is not True:
            fail(tag, "tokens changed, so the trap was not reproduced")
        if c.get("payload_unchanged") is not True:
            fail(tag, "payload changed: this is not a position-only corruption")
        if len(c.get("distinct_values") or []) < 2:
            fail(tag, "no inconsistency was introduced, the control is vacuous")
        if len(c.get("offenders") or {}) == 1:
            single_layer += 1
    if po and single_layer == 0:
        fail("position controls", "no single-layer corruption case: a same-layer check suffices")
    if not any(f.startswith("position control") for f in FAILS):
        ok("position controls",
           f"{len(po)} position-only cases: logits and tokens unchanged, invariant fires, "
           f"{single_layer} single-layer")

    # --- 3. the numeric control, and its honest weakness
    ctl = d.get("controls") or {}
    floor = ctl.get("continuation_gate_clean_delta")
    if not isinstance(floor, float) or floor >= 1e-12:
        fail("continuation gate", f"clean-cache floor {floor!r} is not a clean floor")
    ssm = ctl.get("ssm_corruption") or []
    if not ssm:
        fail("continuation gate", "no SSM corruption rows")
    for r in ssm:
        tag = f"ssm control L{r.get('layer')} eps{r.get('noise_frac_of_state_rms')}"
        if "gate_detected" not in r or "argmax_diverged" not in r:
            fail(tag, "row does not record both detectors")
            continue
        if isinstance(floor, float) and r.get("continuation_gate_max_delta"):
            if r["continuation_gate_max_delta"] > 1e-9 and not r["gate_detected"]:
                fail(tag, "gate saw a delta above 1e-9 but did not fire")
        if r["gate_detected"] and isinstance(floor, float) and floor > 0:
            if r["continuation_gate_max_delta"] < 1e3 * floor:
                fail(tag, "gate fired on a delta within 1e3 of the clean floor")
    smallest = min(ssm, key=lambda r: r.get("noise_frac_of_state_rms", 9)) if ssm else None
    if smallest is not None and not smallest.get("gate_detected"):
        fail("continuation gate", "the smallest tested corruption was not detected")
    weak = [r for r in ssm if r.get("gate_detected") and not r.get("argmax_diverged")]
    if not weak:
        fail("continuation gate",
             "receipt claims argmax is a weak detector but no such row is recorded")
    if not any(f.startswith(("ssm control", "continuation gate")) for f in FAILS):
        ok("continuation gate",
           f"clean floor {floor:.3g}; gate catches "
           f"{smallest.get('noise_frac_of_state_rms', 0) * 100:.3g}% of state RMS where argmax "
           f"is silent in {len(weak)}/{len(ssm)} rows")

    # --- 4. structural controls
    trunc = ctl.get("truncated") or []
    if len(trunc) < 6:
        fail("truncated controls", f"{len(trunc)} cases, 6 expected")
    for c in trunc:
        if c.get("rejected") is not True or not c.get("error"):
            fail(f"truncated {c.get('case')}", "not rejected, or rejected without an error")
    if not any(f.startswith("truncated") for f in FAILS):
        ok("truncated controls", f"{len(trunc)}/6 malformed blobs rejected with errors")

    pt = ctl.get("payload_tampering") or {}
    if (pt.get("bitflip_rejected") or {}).get("rejected") is not True:
        fail("payload tampering", "a raw bit-flip was not rejected")
    if pt.get("consistent_reader_accepts") is not True:
        fail("payload tampering", "the hash-corrected rewrite was not accepted, so the case is void")
    if pt.get("consistent_invariant_consistent") is not True:
        fail("payload tampering", "the invariant fired on a hash-corrected rewrite (wrong layer)")
    if pt.get("consistent_argmax_silent") is not True:
        fail("payload tampering",
             "argmax moved on the consistent rewrite: the receipt's own claim is unsupported")
    if pt.get("consistent_gate_fires") is not True:
        fail("payload tampering", "the continuation gate missed a hash-corrected rewrite")
    if isinstance(floor, float) and (pt.get("consistent_gate_delta") or 0) < 1e3 * floor:
        fail("payload tampering", "gate delta is not clearly above the clean floor")
    if not any(f.startswith(("payload tampering", "truncated")) for f in FAILS):
        ok("payload tampering",
           "bit-flip rejected; consistent rewrite passes format and invariant, argmax silent, "
           "continuation gate fires")

    # --- 5. independence, read from the producer's own source rather than claimed
    ind_dir = path.parent
    imports = []
    for src in ("blob_reader_b.py", "verify_invariant.py"):
        f = ind_dir / src
        if not f.is_file():
            continue
        for line in f.read_text().splitlines():
            s = line.strip()
            if s.startswith(("import ", "from ")):
                imports.append((src, s))
    borrowed = [(s, ln) for s, ln in imports
                if any(m in ln for m in BRANCH_A_MODULES)]
    if borrowed:
        fail("branch B independence", f"imports branch A code: {borrowed}")
    elif not imports:
        fail("branch B independence", "no import lines found, cannot confirm independence")
    else:
        ok("branch B independence",
           f"{len(imports)} import lines in branch B's reader/verifier, none from "
           f"{list(BRANCH_A_MODULES)}")

    # --- 6. branch A's evidence untouched, verified here and not taken on trust
    manifest = run / "SHA256SUMS.txt"
    declared = d.get("branch_a_manifest_unmodified") or {}
    if not manifest.is_file():
        fail("branch A manifest", "SHA256SUMS.txt absent from the run root")
    else:
        import subprocess
        proc = subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS.txt"],
                              cwd=run, capture_output=True, text=True)
        good = sum(1 for ln in proc.stdout.splitlines() if ln.endswith(": OK"))
        if proc.returncode != 0:
            fail("branch A manifest", f"shasum -c exited {proc.returncode}: "
                                      f"{proc.stdout[-200:] or proc.stderr[-200:]}")
        elif declared.get("files_checked") not in (None, good):
            fail("branch A manifest", f"receipt claims {declared.get('files_checked')} files, "
                                      f"shasum verified {good}")
        else:
            ok("branch A manifest", f"{good} files verify, branch B wrote only its subdirectory")

    if d.get("all_pass") is not True:
        fail("position invariant", "producer all_pass is not true")


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run = Path(args[0]) if args else newest_run_dir()
    if run is None or not run.is_dir():
        print("no cache-resume run directory found; nothing to verify yet")
        return 2
    print(f"verifying {run}")
    seen = 0
    single = run / "RESUME_RECEIPT.json"
    if single.is_file():
        d = json.loads(single.read_text())
        if d.get("schema") == "t64.pebble.resume_receipt/1":
            seen = check_single_file(run, d)
            if seen != len(VARIANTS):
                fail("receipts", f"single-file receipt covers {seen}/{len(VARIANTS)} variants")
        else:
            fail("receipts", f"unrecognised single-file schema {d.get('schema')!r}")
    if not seen:
        for variant in VARIANTS:
            p = run / f"RESUME_RECEIPT_{variant}.json"
            if not p.is_file():
                continue
            seen += 1
            check_variant(run, variant, json.loads(p.read_text()))
    if not seen:
        fail("receipts", "no RESUME_RECEIPT_<variant>.json or RESUME_RECEIPT.json in the run directory")
    if "--require-invariant" in sys.argv:
        check_invariant(run)

    print(f"\n{len(FAILS)} failed / {len(CHECKED) + len(FAILS)} checks")
    if FAILS:
        print("G6/G7 NOT MET")
        return 1
    print("G6/G7 MET for the receipts present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
