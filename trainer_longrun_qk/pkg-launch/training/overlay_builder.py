"""Production overlay builder for SplicedRows cooldown data.

Writes an overlay directory with:
  planes.npy     (k, 5, 512) int16   facts training windows
  positions.npy  (k,) int64          ABSOLUTE base rows (start_row + mask index)
  manifest.json  rows, hashes, unique facts tokens/documents, repeat factor
  splice.json    resolved["data"]["splice"] block with pinned sha256 digests

The mask is a deterministic permutation over [start_row, end_row), so only
mask positions are replaced and every non-facts row stays at its original
base[row] in SplicedRows. Facts source selection is explicit (rows or
documents); epochs = facts_rows * stride / unique_facts_tokens is refused
above 4 unless allow_epochs_over_4 is requested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .identity import atomic_json, run_id_of, sha256_file
from .kd_packing import rows_of_planes
from .lineage import load_overlay, validate_overlay, validate_splice_spec

STRIDE = 480
WIDTH = 512
MASK_SEED = 20261226
MAX_EPOCHS = 4.0


def _script_sha() -> str:
    return sha256_file(Path(__file__))


def _validate_epochs(facts_rows: int, unique_tokens: int, allow_over: bool) -> float:
    if facts_rows < 1:
        raise ValueError("facts_rows must be positive")
    if unique_tokens <= 0:
        raise ValueError("facts selection contains no tokens")
    epochs = facts_rows * STRIDE / unique_tokens
    if epochs > MAX_EPOCHS and not allow_over:
        raise ValueError(
            f"facts repeat factor {epochs:.3f} exceeds {MAX_EPOCHS:g} epochs; "
            "select more facts rows/documents or pass --allow-epochs-over-4")
    return epochs


def _docs_from_tokens(flat: np.ndarray) -> list[np.ndarray]:
    eos = np.flatnonzero(flat == 0)
    docs = []
    s = 0
    for e in eos:
        d = flat[s:e + 1]
        s = int(e) + 1
        if len(d) >= 3 and d[:-1].min() > 0:
            docs.append(d.astype(np.uint16, copy=False))
    return docs


def read_facts_documents(facts_dir: Path, *, source_rows: int | None = None,
                         source_docs: int | None = None):
    """Read complete documents from a facts set with an explicit selection.

    Exactly one of source_rows (prefix rows of facts train.npy) or source_docs
    (enough prefix rows to obtain that many complete documents) is required.
    No silent SRC_ROWS default exists.
    """
    if (source_rows is None) == (source_docs is None):
        raise ValueError("give exactly one of facts_source_rows or facts_documents")
    if source_rows is not None and (type(source_rows) is not int or source_rows < 1):
        raise ValueError("facts_source_rows must be a positive integer")
    if source_docs is not None and (type(source_docs) is not int or source_docs < 1):
        raise ValueError("facts_documents must be a positive integer")
    facts_dir = Path(facts_dir)
    train_path = facts_dir / "train.npy"
    if not train_path.is_file():
        raise ValueError(f"missing facts train.npy: {train_path}")
    fp = np.load(train_path, mmap_mode="r", allow_pickle=False)
    if fp.ndim != 3 or tuple(fp.shape[1:]) != (5, WIDTH):
        raise ValueError(f"facts train.npy must have shape (rows, 5, {WIDTH})")
    manifest_path = facts_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
    if manifest and int(manifest.get("row_tokens", STRIDE)) < STRIDE:
        raise ValueError("facts manifest row_tokens is smaller than the 480-token stride")

    if source_rows is not None:
        if source_rows > fp.shape[0]:
            raise ValueError("facts_source_rows exceeds facts train.npy rows")
        rows_used = source_rows
        x = np.asarray(fp[:rows_used, 0, :STRIDE]).reshape(-1)
        tail = np.asarray(fp[rows_used - 1, 1, STRIDE - 1:STRIDE]).reshape(1)
        flat = np.concatenate([x, tail]).astype(np.uint16)
        docs = _docs_from_tokens(flat)
    else:
        # Grow a prefix until exactly source_docs complete documents are found.
        docs = []
        rows_used = 0
        chunk = 2048
        chunks = []
        while len(docs) < source_docs and rows_used < fp.shape[0]:
            take = min(chunk, fp.shape[0] - rows_used)
            start = rows_used
            rows_used += take
            chunks.append(np.asarray(fp[start:rows_used, 0, :STRIDE]).reshape(-1))
            tail = np.asarray(fp[rows_used - 1, 1, STRIDE - 1:STRIDE]).reshape(1)
            flat = np.concatenate(chunks + [tail]).astype(np.uint16)
            docs = _docs_from_tokens(flat)
        if len(docs) < source_docs:
            raise ValueError("facts set has fewer documents than requested")
        docs = docs[:source_docs]
    if not docs:
        raise ValueError("facts selection yielded no complete documents")
    info = dict(source_rows=rows_used,
                source_rows_requested=source_rows,
                documents_requested=source_docs,
                manifest_sha256=sha256_file(manifest_path) if manifest_path.is_file() else None,
                manifest_format=manifest.get("format"))
    return docs, info


def _pack_simple(docs, n_rows: int, seed: int) -> np.ndarray:
    """Deterministic CPU fallback packer: contiguous 481-token windows over docs.

    It uses rows_of_planes exactly like the production path. It exists for
    CPU tests and hosts without Megatron; production should use megatron.
    """
    stream = np.concatenate([np.asarray(d, dtype=np.int32) for d in docs])
    if stream.size < 2:
        raise ValueError("facts documents are too short to pack")
    data = np.zeros((n_rows, 5, WIDTH), dtype=np.int16)
    for i in range(n_rows):
        ids = np.empty(STRIDE + 1, dtype=np.int32)
        base = (i * STRIDE) % stream.size
        idx = (base + np.arange(STRIDE + 1)) % stream.size
        ids[:] = stream[idx]
        x, y = data[i, 0], data[i, 1]
        x[:STRIDE] = ids[:-1]
        y[:STRIDE] = ids[1:]
        seg, pos, mask = rows_of_planes(x[None, :], y[None, :])
        data[i, 2], data[i, 3], data[i, 4] = seg[0], pos[0], mask[0]
        data[i, 2][x == 0] = -1
        data[i, 3][x == 0] = 0
    return data


def _pack_megatron(docs, n_rows: int, seed: int, work_dir: Path) -> np.ndarray:
    """Production facts-window packer using n1data/Megatron GPTDataset."""
    try:
        from n1data.megatron import index_documents, checked_options, TokenIds, check_version
        from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
        from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
    except ImportError as exc:
        raise ImportError(
            "Megatron facts packer unavailable; run on the trainer host with "
            "n1data and mcore on PYTHONPATH, or pass packer='simple'") from exc
    facts_out = work_dir / "facts"
    info = index_documents(facts_out, docs)
    check_version()
    cfg = GPTDatasetConfig(
        random_seed=seed, sequence_length=STRIDE,
        blend=([str(facts_out)], [float(n_rows)]), split="1,0,0",
        tokenizer=TokenIds(), path_to_cache=str(work_dir / "index"),
        **checked_options(None))
    train, _, _ = BlendedMegatronDatasetBuilder(GPTDataset, [n_rows, 0, 0], lambda: True, cfg).build()
    ds = train.datasets[0] if hasattr(train, "datasets") else train
    if len(ds.document_index) != len(ds.indices):
        raise RuntimeError("facts GPTDataset index mismatch")
    ids = np.empty((n_rows, STRIDE + 1), dtype="<u2")
    for i in range(n_rows):
        toks, _, _ = ds._query_document_sample_shuffle_indices(i)
        if len(toks) != STRIDE + 1:
            raise RuntimeError("facts window length differs from 481")
        ids[i] = toks
    data = np.zeros((n_rows, 5, WIDTH), dtype="<i2")
    x, y, seg, pos, mask = data.transpose(1, 0, 2)
    x[:, :STRIDE], y[:, :STRIDE] = ids[:, :-1], ids[:, 1:]
    s, p, m = rows_of_planes(x, y)
    seg[:], pos[:], mask[:] = s, p, m
    seg[x == 0] = -1
    pos[x == 0] = 0
    if not (np.array_equal(mask, x > 0) and not mask[:, STRIDE:].any() and (mask.sum(1) > 0).all()):
        raise RuntimeError("facts packer planes failed validation")
    return data.astype(np.int16, copy=False)


def build_overlay(facts_dir: Path, base_dir: Path, out_dir: Path, *,
                  start_row: int, end_row: int, facts_rows: int,
                  facts_source_rows: int | None = None,
                  facts_documents: int | None = None,
                  mask_seed: int = MASK_SEED,
                  allow_epochs_over_4: bool = False,
                  packer: str = "megatron",
                  packer_fn=None,
                  seed: int = 181218) -> dict:
    """Build and validate a production overlay directory.

    Returns {"splice": ..., "manifest": ..., "epochs": ...}; splice is the
    resolved["data"]["splice"] block with verified absolute positions/hashes.
    """
    if type(start_row) is not int or type(end_row) is not int or type(facts_rows) is not int:
        raise ValueError("start_row, end_row and facts_rows must be integers")
    if start_row < 0 or end_row <= start_row or facts_rows < 1:
        raise ValueError("need 0 <= start_row < end_row and facts_rows > 0")
    span = end_row - start_row
    if facts_rows > span:
        raise ValueError("facts_rows cannot exceed the overlay span")
    base_dir = Path(base_dir)
    out_dir = Path(out_dir)
    base_manifest_path = base_dir / "manifest.json"
    if not base_manifest_path.is_file():
        raise ValueError(f"missing base manifest: {base_manifest_path}")
    base_manifest_sha = sha256_file(base_manifest_path)
    base_manifest = json.loads(base_manifest_path.read_bytes())
    if "rows" in base_manifest and int(base_manifest["rows"]) < end_row:
        raise ValueError("end_row exceeds base manifest rows")

    docs, facts_info = read_facts_documents(
        facts_dir, source_rows=facts_source_rows, source_docs=facts_documents)
    unique_tokens = int(sum(len(d) for d in docs))
    unique_docs = len(docs)
    epochs = _validate_epochs(facts_rows, unique_tokens, allow_epochs_over_4)

    if out_dir.exists():
        raise FileExistsError(f"overlay output already exists: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="." + out_dir.name + ".", dir=out_dir.parent))
    try:
        if packer_fn is not None:
            planes = np.asarray(packer_fn(docs, facts_rows, seed))
            packer_name = getattr(packer_fn, "__name__", "custom")
        elif packer == "megatron":
            work = tmp / "packer-work"
            work.mkdir()
            planes = _pack_megatron(docs, facts_rows, seed, work)
            shutil.rmtree(work, ignore_errors=True)
            packer_name = "megatron-core 0.21.0 GPTDataset sequence_length 480 seed 181218"
        elif packer == "simple":
            planes = _pack_simple(docs, facts_rows, seed)
            packer_name = "simple deterministic rows_of_planes packer"
        else:
            raise ValueError("packer must be megatron, simple or a callable")
        planes = np.asarray(planes, dtype=np.int16)
        if planes.shape != (facts_rows, 5, WIDTH):
            raise ValueError("packer did not return (facts_rows, 5, 512) int16")
        rng = np.random.default_rng(mask_seed)
        mask = rng.permutation(span)[:facts_rows]
        positions = np.sort(start_row + mask.astype(np.int64)).astype(np.int64)
        validate_overlay(planes, positions, start_row, end_row)

        planes_path = tmp / "planes.npy"
        positions_path = tmp / "positions.npy"
        np.save(planes_path, planes, allow_pickle=False)
        np.save(positions_path, positions, allow_pickle=False)
        os.chmod(planes_path, 0o644)
        os.chmod(positions_path, 0o644)
        planes_sha = sha256_file(planes_path)
        positions_sha = sha256_file(positions_path)
        final_out = out_dir.resolve()
        splice = {
            "base": str(base_dir.resolve()),
            "base_manifest_sha": base_manifest_sha,
            "overlay": str(final_out),
            "overlay_sha256": planes_sha,
            "start_row": start_row,
            "positions_sha256": positions_sha,
        }
        validate_splice_spec(splice)
        manifest = {
            "format": "splice-overlay-v1",
            "rows": facts_rows,
            "span_rows": span,
            "start_row": start_row,
            "end_row": end_row,
            "mask_seed": mask_seed,
            "positions": {"count": facts_rows, "dtype": "int64",
                          "first": int(positions[0]), "last": int(positions[-1]),
                          "sha256": positions_sha, "absolute": True},
            "planes": {"shape": list(planes.shape), "dtype": "int16", "sha256": planes_sha},
            "hashes": {"planes_sha256": planes_sha, "positions_sha256": positions_sha,
                       "base_manifest_sha": base_manifest_sha},
            "unique_facts": {"documents": unique_docs, "tokens": unique_tokens,
                             **facts_info},
            "epoch_count": epochs,
            "repeat_factor": epochs,
            "facts_rows": facts_rows,
            "epochs_over_4_allowed": bool(allow_epochs_over_4),
            "packer": packer_name,
            "seed": seed,
            "builder_sha256": _script_sha(),
            "splice": splice,
        }
        atomic_json(tmp / "manifest.json", manifest)
        atomic_json(tmp / "splice.json", splice)
        os.replace(tmp, final_out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    # Validate the published artifact through the production loader.
    load_overlay(splice, verify=True, mmap=True)
    rows, pos = load_overlay(splice, verify=False, mmap=False)
    validate_overlay(rows, pos, start_row, end_row)
    return {"splice": splice, "manifest": manifest, "epochs": epochs,
            "planes_path": out_dir / "planes.npy", "positions_path": out_dir / "positions.npy"}


def set_resolved_splice(resolved: dict, splice: dict) -> dict:
    """Return a copy of resolved.json with splice pinned and run_id recomputed."""
    validate_splice_spec(splice)
    if splice["base_manifest_sha"] != resolved.get("data_sha"):
        raise ValueError("splice.base_manifest_sha differs from resolved.json data_sha")
    out = json.loads(json.dumps(resolved))
    out["data"]["splice"] = splice
    out["run_id"] = run_id_of(out)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--facts", required=True, type=Path, help="Facts set directory with train.npy")
    p.add_argument("--base", required=True, type=Path, help="Base packed-data directory")
    p.add_argument("--output", required=True, type=Path, help="Overlay output directory")
    p.add_argument("--start-row", required=True, type=int)
    p.add_argument("--end-row", required=True, type=int)
    p.add_argument("--facts-rows", required=True, type=int, help="Number of overlay rows k")
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--facts-source-rows", type=int,
                     help="Explicit prefix rows read from the facts set")
    sel.add_argument("--facts-documents", type=int,
                     help="Explicit number of unique facts documents to select")
    p.add_argument("--mask-seed", type=int, default=MASK_SEED)
    p.add_argument("--allow-epochs-over-4", action="store_true")
    p.add_argument("--packer", choices=("megatron", "simple"), default="megatron")
    p.add_argument("--seed", type=int, default=181218)
    args = p.parse_args(argv)
    result = build_overlay(
        args.facts, args.base, args.output, start_row=args.start_row,
        end_row=args.end_row, facts_rows=args.facts_rows,
        facts_source_rows=args.facts_source_rows,
        facts_documents=args.facts_documents,
        mask_seed=args.mask_seed,
        allow_epochs_over_4=args.allow_epochs_over_4,
        packer=args.packer, seed=args.seed)
    print(json.dumps({"splice": result["splice"],
                      "epoch_count": result["epochs"],
                      "rows": result["manifest"]["rows"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
