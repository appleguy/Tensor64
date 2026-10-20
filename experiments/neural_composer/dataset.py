"""Rights-aware, offline NES-MDB SMF ingestion with source integrity receipts."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from .midi import decode_midi, MIDIError
from .score import save, load

SPLITS = {"train": "train", "valid": "valid", "validation": "valid", "val": "valid", "test": "test"}
SOURCE = "https://github.com/chrisdonahue/nesmdb"
SCHEMA = "tensor64-neural-composer-dataset-v1"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def ingest(root: Path, output: Path, *, rights_status="research-only-unverified",
           evidence="", dataset_revision="unspecified", max_seconds=600):
    """Do not download or approve rights. The input must contain split/*.mid.

    The caller's rights attestation is retained, but not independently verified.
    Derived score files and the private manifest belong in an ignored/private
    location; no original MIDI or score content is committed to source control.
    """
    if rights_status not in ("research-only-unverified", "reviewed-cleared"):
        raise ValueError("invalid rights classification")
    if rights_status == "reviewed-cleared" and not evidence.strip():
        raise ValueError("reviewed-cleared requires a rights evidence locator")
    root, output = Path(root).resolve(), Path(output).resolve()
    if not root.is_dir() or output == root or root in output.parents:
        raise ValueError("invalid root or output")
    midi_files = sorted(root.rglob("*.mid"))
    if not midi_files:
        raise ValueError("no *.mid files in source root")
    output.mkdir(parents=True, exist_ok=True)
    (output / "scores").mkdir(exist_ok=True)
    songs, rejected = [], []
    for path in midi_files:
        try:
            if path.is_symlink() or root not in path.resolve().parents:
                raise ValueError("symlinks or escaped paths are not admitted")
            relative = path.relative_to(root)
            split = SPLITS.get(relative.parts[0].lower())
            if split is None:
                raise ValueError("expected train/valid/test split directory")
            raw = path.read_bytes()
            digest = sha256(raw)
            rows, stats = decode_midi(raw, max_seconds=max_seconds)
            sid = sha256(str(relative).encode() + bytes.fromhex(digest))[:24]
            score_rel = "scores/" + sid + ".t64s"
            save(output / score_rel, rows)
            songs.append({
                "id": sid, "split": split, "source_relpath": str(relative),
                "source_sha256": digest, "derived_path": score_rel,
                "derived_sha256": sha256((output / score_rel).read_bytes()),
                **stats,
            })
        except (MIDIError, ValueError, OSError) as exc:
            rejected.append({"path": str(path.relative_to(root)), "reason": str(exc)})
    if not songs:
        raise ValueError(f"all MIDI rejected; first error: {rejected[:1]}")
    receipt = {
        "schema": SCHEMA, "source": SOURCE, "dataset_revision": dataset_revision,
        "rights_status": rights_status, "rights_evidence": evidence,
        "rights_note": "Code license is not a grant to commercial game compositions; personal research only unless works are independently cleared.",
        "conversion": "SMF named tracks -> 24Hz four-voice monophonic most-recent-note state; velocity and timbre discarded",
        "songs": songs, "rejected": rejected,
    }
    (output / "manifest.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


def open_manifest(path: Path):
    path = Path(path).resolve()
    m = json.loads(path.read_text())
    if m.get("schema") != SCHEMA or not isinstance(m.get("songs"), list):
        raise ValueError("not a Neural Composer manifest")
    return path.parent, m


def iter_scores(manifest: Path, split: str):
    root, metadata = open_manifest(manifest)
    for song in metadata["songs"]:
        if song["split"] != split:
            continue
        rel = Path(song["derived_path"])
        if rel.is_absolute() or ".." in rel.parts or root not in (root / rel).resolve().parents:
            raise ValueError("unsafe derived path")
        raw = (root / rel).read_bytes()
        if sha256(raw) != song["derived_sha256"]:
            raise ValueError("score content digest mismatch: " + song["id"])
        yield song["id"], load(root / rel)
