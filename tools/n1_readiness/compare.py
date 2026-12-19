"""Checked paired evalwin comparison. A is the candidate. Units are nats/target."""

import argparse
import hashlib
import json
import math
import re

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with np.load(path, allow_pickle=False) as z:
        count, loss, key = (z[k] for k in ("targets", "nll", "window_sha"))
        meta = json.loads(str(z["meta"].item())) if "meta" in z else None
        if "bucket_nll" in z or "bucket_targets" in z:
            n, ell = z["bucket_targets"], z["bucket_nll"]
            require(
                n.ndim == 2 and n.shape == ell.shape and n.shape[0] == len(count),
                "bucket shapes",
            )
            require(
                n.dtype.kind in "iu" and np.all((0 <= n) & (n <= 512)), "bucket counts"
            )
            require(
                np.isfinite(ell).all()
                and np.all(ell >= 0)
                and np.all(ell[n == 0] == 0),
                "bucket loss",
            )
            require(
                np.array_equal(n.sum(axis=1), count)
                and np.allclose(ell.sum(axis=1), loss, atol=1e-6, rtol=1e-6),
                "bucket totals",
            )
    require(
        count.ndim == 1 and count.size >= 2 and count.shape == loss.shape == key.shape,
        "window shape",
    )
    require(
        count.dtype.kind in "iu" and np.all((count >= 0) & (count <= 512)),
        "target counts",
    )
    require(key.dtype.kind in "iuSU" and all(key.tolist()), "keys")
    require(
        loss.dtype.kind in "fiu" and np.isfinite(loss).all() and np.all(loss >= 0),
        "loss values",
    )
    require(
        np.all(loss[count == 0] == 0) and np.count_nonzero(count) >= 2,
        "empty or masked windows",
    )
    if meta is not None:
        require(
            type(meta["width"]) is int
            and 1 <= meta["width"] <= 512
            and type(meta["targets"]) is int
            and math.isfinite(meta["mean_nll"]),
            "metadata shape",
        )
        require(
            meta["targets"] == int(count.sum()) and np.all(count <= meta["width"]),
            "metadata totals",
        )
        require(
            math.isclose(
                float(loss.astype("f8").sum() / count.sum()),
                meta["mean_nll"],
                abs_tol=1e-6,
            ),
            "metadata mean",
        )
        for k in ("set_sha256", "ckpt_sha256", "scorer"):
            require(re.fullmatch("[a-f0-9]{64}", meta[k]), k)
    return count, loss.astype("f8"), key, meta


def directory_ledger(raw, sidecar):
    """Build the doc128 ledger from the original int16 tensor and source offsets."""
    with open(raw, "rb") as stream:
        pin = hashlib.file_digest(stream, "sha256").hexdigest()
    rows = np.load(raw, mmap_mode="r", allow_pickle=False)
    require(
        rows.dtype == np.dtype("<i2") and rows.shape[1:] == (5, 128),
        "doc128 row format",
    )
    hashes = np.asarray(
        [
            int.from_bytes(hashlib.sha256(row.tobytes()).digest()[:8], "big")
            for row in rows
        ],
        dtype="uint64",
    )
    masks = rows[:, 4] > 0
    require(
        np.array_equal(masks, rows[:, 2] >= 0)
        and np.all(masks[:, 0])
        and not np.any(masks[:, 1:] & ~masks[:, :-1]),
        "window mask",
    )
    with np.load(sidecar, allow_pickle=False) as ids:
        docs = ids["doc128"]
    require(
        docs.shape == (len(rows), 5)
        and docs.dtype.kind in "iu"
        and np.all(docs[:, :3] >= 0)
        and np.all(docs[:, 1] == docs[:, 2])
        and np.all(docs[:, 3] == 0),
        "document metadata",
    )
    groups = np.unique(docs[:, [0, 2]], axis=0, return_inverse=True)[1].ravel()
    return {
        "window_sha": hashes,
        "targets": masks.sum(axis=1),
        "document_id": groups,
        "set_sha256": pin,
    }


def bind_ledger(file, ledger):
    count, _, keys, meta = read(file)
    require(
        meta is not None
        and meta["set_sha256"] == ledger["set_sha256"]
        and meta["width"] == 128,
        "score panel",
    )
    require(
        keys.dtype == ledger["window_sha"].dtype
        and np.array_equal(keys, ledger["window_sha"]),
        "not the frozen order",
    )
    require(np.array_equal(count, ledger["targets"]), "mask changed")
    return meta


def paired(a, b, label="", groups=None):
    n, x, ka, ma = read(a)
    m, y, kb, mb = read(b)
    require(n.dtype == m.dtype and np.array_equal(n, m), "target counts differ")
    require(ka.dtype == kb.dtype and np.array_equal(ka, kb), "window hashes differ")
    require((ma is None) == (mb is None), "one missing metadata record")
    if ma is not None:
        for k in ("width", "set_sha256", "scorer"):
            require(ma[k] == mb[k], k + " differs")
    total = int(n.sum())
    avg_x, avg_y = float(x.sum() / total), float(y.sum() / total)
    delta = avg_x - avg_y
    # Sums of influence terms, clustered by independent source document if supplied.
    residuals = (x - y) - n.astype("f8") * delta
    active = n > 0
    if groups is not None:
        groups = np.asarray(groups)
        require(
            groups.shape == n.shape and groups.dtype.kind in "iuSU",
            "group shape or type",
        )
        _, index = np.unique(groups[active], return_inverse=True)
        residuals = np.bincount(index.ravel(), weights=residuals[active])
        require(len(residuals) >= 2, "fewer than two active groups")
    else:
        residuals = residuals[active]
    k = len(residuals)
    se = math.sqrt(k / (k - 1) * float(residuals @ residuals)) / total
    require(math.isfinite(se), "non-finite paired SE")
    ci = [delta - 1.96 * se, delta + 1.96 * se]
    return {
        "label": label,
        "a_mean_nll": avg_x,
        "b_mean_nll": avg_y,
        "diff_A_minus_B": delta,
        "paired_se": se,
        "windows": len(n),
        "repeated_keys": len(n) - len(np.unique(ka)),
        "targets": total,
        "groups": k,
        "unit": "document" if groups is not None else "window",
        "ci95": ci,
        "degenerate": se == 0,
        "candidate": ma,
        "control": mb,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate")
    p.add_argument("control")
    p.add_argument("label", nargs="?", default="")
    p.add_argument("--documents", help="ordered NPZ of window_sha and document_id")
    p.add_argument(
        "--doc128",
        nargs=2,
        metavar=("ROWS", "META"),
        help="original doc128.npy and sel_meta.npz",
    )
    args = p.parse_args()
    groups = None
    if args.doc128:
        require(not args.documents, "choose one document source")
        ledger = directory_ledger(*args.doc128)
        for file in (args.candidate, args.control):
            bind_ledger(file, ledger)
        groups = ledger["document_id"]
    if args.documents:
        with np.load(args.documents, allow_pickle=False) as z:
            keys = read(args.candidate)[2]
            require(
                z["window_sha"].dtype == keys.dtype
                and np.array_equal(z["window_sha"], keys),
                "document order",
            )
            groups = z["document_id"]
    print(
        json.dumps(
            paired(args.candidate, args.control, args.label, groups), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
