#!/usr/bin/env python3
"""Streaming exact 13-token eval-overlap decontamination (Bead t-train.30).

Builds every contiguous 13-token window of the eval text variants (same
`pieces` semantics as the corpus-refresh pilot), streams corpus JSONL shards,
and drops each row having >=1 *verified exact* matching window (the 64-bit
rolling hash is only a prefilter; the actual 13 ids are compared).  Windows
never cross record boundaries.  CPU only; at most MAX_WORKERS processes.
Logs contain ids, eval labels and hashes only, never raw text.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import platform
import shutil
import socket
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np  # noqa: E402

N = 13
MAX_WORKERS = 4
SEP = np.uint32(0xFFFFFFFF)  # separator id, outside any tokenizer vocab
MULT = np.uint64(8193)
EVAL_FIELDS = ("question", "prompt", "answer", "neutral_reference", "ultra_reference", "source_passage", "reference")
MAX_LABELS_LOGGED = 10


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def poly_hash(view: np.ndarray) -> np.ndarray:
    """view: (m, 13) integer array -> uint64 polynomial hash per window (pilot hash)."""
    hh = np.zeros(len(view), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(N):
            hh = hh * MULT + view[:, j].astype(np.uint64)
    return hh


def labeled_pieces(row: dict):
    """Same selection/order as pilot `pieces`, with field labels."""
    out = []
    for k in EVAL_FIELDS:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            out.append((k, v))
    q = row.get("question") or row.get("prompt")
    a = row.get("answer") or row.get("neutral_reference") or row.get("ultra_reference")
    if q and a:
        out.append(("question+answer", q + " " + a))
    return out


def read_eval_variants(paths):
    """Returns list of (label, text); label = '<file>:<row>:<field>' (row = 0-based valid-row index)."""
    variants = []
    for p in paths:
        p = Path(p)
        ridx = 0
        with p.open("rb") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    raise SystemExit(f"eval file {p.name}: malformed JSON line (would silently shrink the eval index)")
                if not isinstance(row, dict):
                    raise SystemExit(f"eval file {p.name}: non-object JSON line")
                for field, text in labeled_pieces(row):
                    variants.append((f"{p.name}:{ridx}:{field}", text))
                ridx += 1
    return variants


class EvalIndex:
    """Hash prefilter (sorted uint64) + exact window->label dict."""

    hasher = staticmethod(poly_hash)

    def __init__(self, tokenizer, variants):
        # truncation would hide windows past max_length (false negatives); padding would index
        # all-pad windows (mass false drops). Both are tokenizer.json state: force them off.
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self.tokenizer = tokenizer
        self.exact: dict = {}
        self.n_variants = len(variants)
        self.n_short_variants = 0
        for label, text in variants:
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) < N:
                self.n_short_variants += 1
                continue
            for i in range(len(ids) - N + 1):
                self.exact.setdefault(tuple(ids[i:i + N]), label)
        self._build_hashes()

    def _build_hashes(self):
        if self.exact:
            arr = np.array(list(self.exact.keys()), dtype=np.uint32)
            hs = type(self).hasher(arr)
            self.queries = np.unique(hs)
        else:
            self.queries = np.zeros(0, dtype=np.uint64)

    def match_batch(self, id_lists):
        """Per doc: None if no verified hit else dict(n_windows,first_pos,hash,labels)."""
        out = [None] * len(id_lists)
        lens = np.array([len(x) for x in id_lists], dtype=np.int64)
        if len(self.queries) == 0 or not (lens >= N).any():
            return out, 0
        parts = []
        for x in id_lists:
            parts.append(np.asarray(x, dtype=np.uint32))
            parts.append(np.array([SEP], dtype=np.uint32))
        flat = np.concatenate(parts)
        starts = np.concatenate(([0], np.cumsum(lens + 1)[:-1]))
        view = np.lib.stride_tricks.sliding_window_view(flat, N)
        hh = type(self).hasher(view)
        ix = np.searchsorted(self.queries, hh)
        good = ix < len(self.queries)
        good[good] &= self.queries[ix[good]] == hh[good]
        pos = np.flatnonzero(good)
        collisions = 0
        if len(pos):
            did = np.searchsorted(starts, pos, side="right") - 1
            for p, d in zip(pos.tolist(), did.tolist()):
                if p + N > starts[d] + lens[d]:
                    continue  # would span the separator / another record
                key = tuple(view[p].tolist())
                label = self.exact.get(key)
                if label is None:
                    collisions += 1  # hash hit but ids differ -> not a match
                    continue
                rec = out[d]
                if rec is None:
                    rec = out[d] = {"n_windows": 0, "first_pos": p - int(starts[d]),
                                    "hash": format(int(hh[p]), "016x"), "labels": collections.OrderedDict()}
                rec["n_windows"] += 1
                rec["labels"].setdefault(label, None)
        for rec in out:
            if rec is not None:
                rec["labels"] = list(rec["labels"])
        return out, collisions


# ---- worker side -----------------------------------------------------------
_INDEX: EvalIndex | None = None


def process_lines(index: EvalIndex, lines):
    """lines: list[bytes] -> list of result tuples (status, doc_id, match, ntok) in order.
    status: 'blank' | 'malformed' | 'no_text' | 'keep' | 'drop'."""
    res = [None] * len(lines)
    texts, where, rows = [], [], {}
    for i, line in enumerate(lines):
        if not line.strip():
            res[i] = ("blank", None, None, 0)
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            row = None
        if not isinstance(row, dict):
            res[i] = ("malformed", None, None, 0)
            continue
        did = row.get("id")
        if not isinstance(did, str):
            did = row.get("doc_id")
        did = did if isinstance(did, str) else None
        t = row.get("text")
        # Fail-closed: a row with no scannable text is dropped (never kept unscanned). Validity is judged on
        # t.strip() only; valid text is scanned and kept byte-for-byte unchanged (no whitespace normalisation).
        if not isinstance(t, str) or not t.strip():
            kind = "absent" if "text" not in row else ("blank" if isinstance(t, str) else "non_string")
            res[i] = ("no_text", did, kind, 0)
            continue
        texts.append(t)
        where.append((i, did))
    stats = {"collisions": 0}
    if texts:
        enc = index.tokenizer.encode_batch(texts, add_special_tokens=False)
        ids = [e.ids for e in enc]
        matches, coll = index.match_batch(ids)
        stats["collisions"] = coll
        for (i, did), m, x in zip(where, matches, ids):
            res[i] = ("drop" if m else "keep", did, m, len(x))
    return res, stats


def _worker_init(index):
    global _INDEX
    _INDEX = index


def _worker_run(args):
    seq, lines = args
    res, stats = process_lines(_INDEX, lines)
    return seq, res, stats


# ---- driver ----------------------------------------------------------------
def batches(f, batch_size, hasher):
    buf = []
    for line in f:
        hasher.update(line)
        buf.append(line)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf  # final partial batch


def ordered_results(batch_iter, index, workers):
    """Yield (lines, results, stats) in input order with bounded in-flight work."""
    if workers <= 1:
        for lines in batch_iter:
            res, stats = process_lines(index, lines)
            yield lines, res, stats
        return
    ctx = mp.get_context("fork")
    window = workers * 2
    pend = collections.deque()
    with ctx.Pool(workers, initializer=_worker_init, initargs=(index,)) as pool:
        for seq, lines in enumerate(batch_iter):
            pend.append((lines, pool.apply_async(_worker_run, ((seq, lines),))))
            while len(pend) >= window:
                l, a = pend.popleft()
                _, res, stats = a.get()
                yield l, res, stats
        while pend:
            l, a = pend.popleft()
            _, res, stats = a.get()
            yield l, res, stats


MARKER_MAGIC = "decontam13-staging-v1"
_STAGE_FILE_SUFFIXES = (".kept.jsonl", ".drops.jsonl", ".summary.json")


def _boundary(name: str) -> None:
    """Deterministic crash/failure-injection point (no-op in production; tests patch it)."""


class Staged:
    """Exclusive-create a file inside the private staging directory (published later as a whole directory)."""

    def __init__(self, path: Path):
        self.stage = path
        self.fh = open(self.stage, "xb")
        self.h = hashlib.sha256()
        self.size = 0

    def write(self, b: bytes):
        self.fh.write(b)
        self.h.update(b)
        self.size += len(b)

    def close(self):
        if not self.fh.closed:
            self.fh.flush()
            os.fsync(self.fh.fileno())
            self.fh.close()

    def abort(self):
        try:
            self.fh.close()
        except Exception:
            pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stage_names(outdir: Path, token: str):
    base = f".{outdir.name}.staging-{token}"
    return outdir.parent / base, outdir.parent / (base + ".owner")


def _create_stage(outdir: Path):
    """Unique staging dir + sibling owner marker (marker first, so a crash never leaves an unowned dir)."""
    token = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"
    stage, marker = _stage_names(outdir, token)
    info = {"magic": MARKER_MAGIC, "token": token, "pid": os.getpid(), "host": socket.gethostname(),
            "created": time.time(), "target": outdir.name}
    with open(marker, "xb") as f:
        f.write(json.dumps(info).encode())
        f.flush()
        os.fsync(f.fileno())
    try:
        os.mkdir(stage)
    except BaseException:
        os.unlink(marker)
        raise
    return stage, marker


def _remove_stage(stage: Path, marker: Path, strict: bool) -> bool:
    """Remove a staging dir we created. strict=True (stale sweep): only whitelisted regular files, else leave."""
    if stage.is_symlink() or (stage.exists() and not stage.is_dir()):
        return False
    if stage.exists():
        if strict:
            for e in stage.iterdir():
                ok = e.is_file() and not e.is_symlink() and (e.name == "manifest.json" or e.name.endswith(_STAGE_FILE_SUFFIXES))
                if not ok:
                    return False
            for e in stage.iterdir():
                e.unlink()
            stage.rmdir()
        else:
            shutil.rmtree(stage, ignore_errors=True)
    try:
        marker.unlink()
    except FileNotFoundError:
        pass
    return True


def sweep_stale_stages(outdir: Path):
    """Reclaim staging dirs left by hard-killed runs targeting this output name.

    Strictly bounded: only `.<name>.staging-<token>.owner` markers with valid decontam13 JSON whose token matches the
    filename, whose host is this host and whose pid is dead.  A live (or recycled-live) pid is never touched, a dir
    holding any non-decontam entry is left alone.  Returns list of removed staging dir names."""
    removed = []
    host = socket.gethostname()
    for marker in sorted(outdir.parent.glob(f".{outdir.name}.staging-*.owner")):
        try:
            info = json.loads(marker.read_bytes())
            token = info["token"]
            if (info["magic"] != MARKER_MAGIC or info["target"] != outdir.name or not isinstance(info["pid"], int)
                    or not isinstance(token, str) or _stage_names(outdir, token)[1] != marker):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if info["host"] != host or _pid_alive(info["pid"]):
            continue
        stage = _stage_names(outdir, token)[0]
        if _remove_stage(stage, marker, strict=True):
            removed.append(stage.name)
    return removed


def _publish_dir(stage: Path, outdir: Path):
    """Atomic directory publication: rename(2) makes the complete output appear at once.  Fails (never merges or
    clobbers) when outdir is a non-empty directory/file; an empty pre-existing outdir is replaced atomically."""
    os.rename(stage, outdir)
    try:
        fd = os.open(outdir.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def out_names(stem):
    return {"kept": f"{stem}.kept.jsonl", "drops": f"{stem}.drops.jsonl", "summary": f"{stem}.summary.json"}


def decontaminate_file(index, src: Path, outdir: Path, workers, batch_size, staged_list):
    # outdir here is the private staging directory
    stem = src.name[:-6] if src.name.endswith(".jsonl") else src.name
    names = out_names(stem)
    kept = Staged(outdir / names["kept"])
    staged_list.append(kept)
    drops = Staged(outdir / names["drops"])
    staged_list.append(drops)
    c = collections.Counter()
    in_hash = hashlib.sha256()
    t0 = time.time()
    lineno = 0
    with open(src, "rb") as f:
        for lines, res, stats in ordered_results(batches(f, batch_size, in_hash), index, workers):
            c["hash_only_collisions_rejected"] += stats["collisions"]
            for line, (status, did, m, ntok) in zip(lines, res):
                lineno += 1
                c["lines"] += 1
                c["body_tokens"] += ntok
                if status == "blank":
                    c["blank_lines_skipped"] += 1
                elif status == "malformed":
                    c["malformed_dropped"] += 1
                    drops.write((json.dumps({"line": lineno, "id": None, "reason": "malformed"}) + "\n").encode())
                elif status == "drop":
                    c["rows_dropped_overlap"] += 1
                    drops.write((json.dumps({
                        "line": lineno, "id": did, "reason": "eval_13gram_exact",
                        "n_matching_windows": m["n_windows"], "first_token_pos": m["first_pos"],
                        "first_window_hash": m["hash"], "eval_labels": m["labels"][:MAX_LABELS_LOGGED],
                        "n_eval_labels": len(m["labels"])}) + "\n").encode())
                elif status == "no_text":
                    c["no_text_dropped"] += 1
                    drops.write((json.dumps({"line": lineno, "id": did, "reason": "no_text",
                                             "text_kind": m}) + "\n").encode())
                else:
                    c["rows_kept"] += 1
                    kept.write(line if line.endswith(b"\n") else line + b"\n")
    kept.close()
    drops.close()
    elapsed = time.time() - t0
    summary = {
        "input": str(src), "input_sha256": in_hash.hexdigest(), "input_bytes": src.stat().st_size,
        "lines": c["lines"], "rows_kept": c["rows_kept"], "rows_dropped_overlap": c["rows_dropped_overlap"],
        "malformed_dropped": c["malformed_dropped"], "blank_lines_skipped": c["blank_lines_skipped"],
        "no_text_dropped": c["no_text_dropped"], "body_tokens": c["body_tokens"],
        "hash_only_collisions_rejected": c["hash_only_collisions_rejected"],
        "elapsed_seconds": round(elapsed, 2),
        "tokens_per_second": round(c["body_tokens"] / elapsed) if elapsed > 0 else None,
        "kept_file": names["kept"], "kept_sha256": kept.h.hexdigest(), "kept_bytes": kept.size,
        "drops_file": names["drops"], "drops_sha256": drops.h.hexdigest(),
    }
    summ = Staged(outdir / names["summary"])
    staged_list.append(summ)
    summ.write((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode())
    summ.close()
    return summary, [kept, drops, summ]


def run(inputs, eval_paths, tokenizer_path, output_dir, workers=2, batch_size=1000, argv=None):
    from tokenizers import Tokenizer
    if not 1 <= workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be in 1..{MAX_WORKERS}")
    if batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    inputs = [Path(p).resolve() for p in inputs]
    outdir = Path(output_dir).resolve()
    stems = [p.name[:-6] if p.name.endswith(".jsonl") else p.name for p in inputs]
    if len(set(stems)) != len(stems):
        raise SystemExit("input file names must be distinct (output names derive from them)")
    for p in inputs:
        if not p.is_file():
            raise SystemExit(f"input missing: {p}")
        if outdir == p.parent:
            raise SystemExit("output dir must not be an input directory (no in-place replacement)")
    if outdir.is_symlink() or (outdir.exists() and not outdir.is_dir()):
        raise SystemExit(f"refusing: output path exists and is not a directory: {outdir}")
    if outdir.exists() and any(outdir.iterdir()):
        raise SystemExit(f"refusing: output path(s) already exist: {sorted(x.name for x in outdir.iterdir())}")
    outdir.parent.mkdir(parents=True, exist_ok=True)
    tok_path = Path(tokenizer_path)
    tok = Tokenizer.from_file(str(tok_path))
    t0 = time.time()
    variants = read_eval_variants(eval_paths)
    index = EvalIndex(tok, variants)
    if not index.exact:
        raise SystemExit("eval produced no 13-token windows: refusing (every row would be kept)")
    build_s = time.time() - t0
    sweep_stale_stages(outdir)
    stage, marker = _create_stage(outdir)
    staged, summaries = [], []
    try:
        _boundary("stage_created")
        for p in inputs:
            s, _files = decontaminate_file(index, p, stage, workers, batch_size, staged)
            summaries.append(s)
            _boundary("source_staged")
        manifest = {
            "tool": "decontam13.py", "bead": "t-train.30", "window_tokens": N,
            "command": argv if argv is not None else sys.argv,
            "python": sys.version.split()[0], "platform": platform.platform(),
            "tokenizer": {"path": str(tok_path), "sha256": sha256_file(tok_path),
                          "tokenizers_version": __import__("tokenizers").__version__},
            "eval": {"files": [{"path": str(Path(e).resolve()), "sha256": sha256_file(e)} for e in eval_paths],
                     "variants": index.n_variants, "short_variants_skipped": index.n_short_variants,
                     "distinct_windows": len(index.exact), "distinct_hashes": int(len(index.queries)),
                     "index_build_seconds": round(build_s, 2)},
            "workers": workers, "batch_size": batch_size,
            "sources": summaries,
            "totals": {k: sum(s[k] for s in summaries) for k in
                       ("lines", "rows_kept", "rows_dropped_overlap", "malformed_dropped", "no_text_dropped", "body_tokens")},
            "note": "no raw text is stored in logs; drops reference corpus ids, eval labels and window hashes",
        }
        man = Staged(stage / "manifest.json")
        staged.append(man)
        man.write((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
        man.close()
        _boundary("before_publish")
        _publish_dir(stage, outdir)
    except BaseException:
        for st in staged:
            st.abort()
        _remove_stage(stage, marker, strict=False)
        raise
    try:
        marker.unlink()
    except FileNotFoundError:
        pass
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Streaming exact 13-token eval-overlap decontamination.")
    ap.add_argument("--input", nargs="+", required=True, help="corpus JSONL shard(s); each needs a distinct file name")
    ap.add_argument("--eval", nargs="+", required=True, help="eval JSONL file(s)")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json (frozen D640)")
    ap.add_argument("--output-dir", required=True, help="new output dir; existing output files are refused")
    ap.add_argument("--workers", type=int, default=2, help=f"1..{MAX_WORKERS} (default 2)")
    ap.add_argument("--batch-size", type=int, default=1000, help="rows per batch (default 1000)")
    a = ap.parse_args(argv)
    m = run(a.input, a.eval, a.tokenizer, a.output_dir, a.workers, a.batch_size,
            argv=[sys.argv[0]] + (argv if argv is not None else sys.argv[1:]))
    for s in m["sources"]:
        print(json.dumps({k: s[k] for k in ("input", "lines", "rows_kept", "rows_dropped_overlap",
                                            "malformed_dropped", "elapsed_seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
