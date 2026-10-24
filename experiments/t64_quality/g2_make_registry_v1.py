#!/usr/bin/env python3
"""Create the source/shard registry consumed by g2_build_root_v1.py.

Usage: g2_make_registry_v1.py OUT.json FILE1.jsonl FILE2.jsonl ...

The listed screened/deduped files define source-id order by first appearance.
Only filenames and the first non-empty JSONL row are inspected; hashes come
from the pinned G1/G2/G3 fetch lists or the verified G1 acquisition inventory.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
PIN_LISTS = tuple(
    HERE / name
    for name in (
        "g1_fetch_list_v1.json",
        "g2_fetch_list_v1.json",
        "g3a_fetch_list_v1.json",
        "g3b_fetch_list_p0.json",
        "g3b_fetch_list_p1.json",
        "g3b_fetch_list_p2.json",
        "g3b_fetch_list_p3.json",
        "g4a_fetch_list_cc_v1.json",
        "g4a_fetch_list_cp_v1.json",
        "g4a_fetch_list_cc_p0_v1.json",
        "g4a_fetch_list_cc_p1_v1.json",
        "g4a_fetch_list_cc_p2_v1.json",
        "g4a_fetch_list_cc_p3_v1.json",
    )
)
DEFAULT_INVENTORY = Path(
    "/Volumes/NVM/Tensor64-Private/working/t64-corpus/"
    "acquisition_20261013/verified_source_inventory_v3.json"
)

# These are the policy receipt hashes recorded by the G1 registry. G1/G2/G3
# use the same frozen screen, so carrying these exact hashes preserves the
# policy provenance without requiring the private G1 work directory at runtime.
POLICY_V1 = {
    "rule_module_sha256": "62ce8feaf0b6cc0c61f2946aaba4a37789490a1007821b219dc4b481b492fa11",
    "marker_list_sha256": "5a7337984b938c9acf3ccdd01beb3c9e03d4ffeacd056fd0381787481cf62078",
}

# Stable source metadata from the G1 registry. Fetch-list licence labels for
# these same datasets vary between list versions; preserve the G1 registry's
# canonical values, including the explicitly requested Cosmopedia wording.
SOURCE_METADATA_V1 = {
    "fineweb_dedup0": {
        "license": "odc-by",
        "revision": "3ba9d605774198c5868892d7a8deda78031a781f",
    },
    "dclm_edu0": {
        "license": "cc-by-4.0",
        "revision": "dbad8ad71224482740cd9c9d353591adbf62fe04",
    },
    "cosmopedia0": {
        "license": "ODC-BY corpus; generator Mixtral-8x7B-Instruct",
        "revision": "3ba9d605774198c5868892d7a8deda78031a781f",
    },
    "wikipedia_en0": {
        "license": "cc-by-sa-3.0+gfdl",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
    },
}

# Exact shard hashes copied from W/registry_g1_v1.json. They let the one-command
# generator resolve G1's existing portions on WRX80 if the Mac inventory file
# is not mounted there. On Mac, the verified inventory remains authoritative.
G1_EXISTING_SHA256 = {
    ("dclm_edu0", "000_00000.parquet"): "69d30589f9497e999406b1ea5bae39b533f8900d60222401655e5a4909892132",
    ("fineweb_dedup0", "train-00000-of-00234.parquet"): "220d0c36f13f24046f080dcd9a9339862d6a0e43f214dd430ed20552c265e309",
    ("cosmopedia0", "train-00000-of-00104.parquet"): "5a25721146377d6e7f288c244e991df93e672b8cc3e535fd4aac5da4cdb1491d",
    ("wikipedia_en0", "train-00000-of-00041.parquet"): "382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677",
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
VARIANT_SUFFIXES = ("_existing", "_persona")


class RegistryError(ValueError):
    """Input or provenance cannot be resolved without guessing."""


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryError(f"cannot read {path}: {exc}") from exc


def load_pinned_entries(paths: Iterable[Path] = PIN_LISTS) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in paths:
        raw = _load_json(Path(path))
        if isinstance(raw, list):
            rows = raw
        elif isinstance(raw, dict):
            rows = raw.get("files", raw.get("sources"))
        else:
            rows = None
        if not isinstance(rows, list):
            raise RegistryError(f"pinned list has no files array: {path}")
        for row in rows:
            if not isinstance(row, dict):
                raise RegistryError(f"invalid pinned entry in {path}")
            required = ("name", "repo", "rev", "path")
            missing = [key for key in required if not row.get(key)]
            if missing:
                raise RegistryError(f"pinned entry missing {','.join(missing)} in {path}")
            entries.append(row)
    return entries


def load_inventory_entries(path: Path | None = None) -> list[dict[str, Any]]:
    configured = os.environ.get("T64_VERIFIED_SOURCE_INVENTORY")
    inventory_path = Path(configured) if configured else (path or DEFAULT_INVENTORY)
    if inventory_path.is_file():
        raw = _load_json(inventory_path)
        rows = raw.get("source_files") if isinstance(raw, dict) else None
        if not isinstance(rows, list):
            raise RegistryError(f"inventory has no source_files array: {inventory_path}")
        return rows

    # The exact G1 registry receipt is the offline fallback for the four
    # already-screened shard-0 portions; no hashes are synthesized here.
    return [
        {"name": source, "remote_path": filename, "sha256": sha}
        for (source, filename), sha in G1_EXISTING_SHA256.items()
    ]


def _identity(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row["name"]), str(row["repo"]), str(row["rev"])


def _sha_or_none(value: Any) -> str | None:
    if isinstance(value, str) and SHA256_RE.fullmatch(value.lower()):
        return value.lower()
    return None


def _parquet_stem(jsonl_name: str) -> tuple[str, bool]:
    name = Path(jsonl_name).name
    if not name.endswith(".jsonl"):
        raise RegistryError(f"expected a .jsonl filename: {jsonl_name}")
    stem = name[:-len(".jsonl")]
    is_existing = False
    while True:
        suffix = next((s for s in VARIANT_SUFFIXES if stem.endswith(s)), None)
        if not suffix:
            break
        if suffix == "_existing":
            is_existing = True
        stem = stem[:-len(suffix)]
    if not stem:
        raise RegistryError(f"cannot derive source shard from filename: {jsonl_name}")
    return stem + ".parquet", is_existing


def _source_hint(path: str) -> str | None:
    """Use the id prefix as the source discriminator when the file is present."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, dict):
                    meta = row.get("meta")
                    if isinstance(meta, dict) and meta.get("source"):
                        return str(meta["source"])
                    doc_id = row.get("id")
                    if isinstance(doc_id, str) and ":" in doc_id:
                        parts = doc_id.split(":")
                        if parts[0] == "normalized_g1_v1" and len(parts) > 1 and parts[1]:
                            return parts[1]
                        return parts[0]
                raise RegistryError(f"first JSONL row has no source-prefixed id: {path}")
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryError(f"cannot inspect first row of {path}: {exc}") from exc
    return None


def _inventory_identity(row: dict[str, Any], aliases: dict[str, tuple[str, str, str]]) -> tuple[str, str, str] | None:
    name = row.get("name")
    return aliases.get(str(name)) if name is not None else None


def build_registry(
    files: Iterable[str],
    *,
    pinned_entries: list[dict[str, Any]] | None = None,
    inventory_entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the three-field registry without opening document bodies."""
    files = list(files)
    if not files:
        raise RegistryError("provide at least one JSONL file")
    pins = load_pinned_entries() if pinned_entries is None else pinned_entries
    inventory = load_inventory_entries() if inventory_entries is None else inventory_entries

    # Assign stable source names from the pin-list name field. A source which
    # occurs once is named <name>0, matching the G1 source IDs in JSONL rows.
    identities: OrderedDict[tuple[str, str, str], None] = OrderedDict()
    for row in pins:
        for field in ("name", "repo", "rev", "path"):
            if not row.get(field):
                raise RegistryError(f"pinned entry missing {field}: {row}")
        identities.setdefault(_identity(row), None)
    next_suffix: defaultdict[str, int] = defaultdict(int)
    source_names: dict[tuple[str, str, str], str] = {}
    aliases: dict[str, tuple[str, str, str]] = {}
    canonical_identities: defaultdict[str, list[tuple[str, str, str]]] = defaultdict(list)
    metadata: dict[tuple[str, str, str], dict[str, str]] = {}
    licenses: defaultdict[tuple[str, str, str], set[str]] = defaultdict(set)
    for identity in identities:
        canonical = identity[0]
        source_name = f"{canonical}{next_suffix[canonical]}"
        next_suffix[canonical] += 1
        source_names[identity] = source_name
        aliases[source_name] = identity
        canonical_identities[canonical].append(identity)
        frozen = SOURCE_METADATA_V1.get(source_name)
        if frozen:
            if frozen["revision"] != identity[2]:
                raise RegistryError(f"pinned revision changed for source {source_name}")
            metadata[identity] = dict(frozen)
    ambiguous_aliases = {name for name, values in canonical_identities.items() if len(values) > 1}
    for name, values in canonical_identities.items():
        if len(values) == 1:
            aliases.setdefault(name, values[0])
    if "pre_1929_books_filtered" in aliases:
        aliases.setdefault("public_library_1929", aliases["pre_1929_books_filtered"])
        aliases.setdefault("public_library_1929_dolma", aliases["pre_1929_books_filtered"])
    if "stackexchange_filtered" in aliases:
        aliases.setdefault("stackexchange", aliases["stackexchange_filtered"])
    if "pubmed_filtered" in aliases:
        aliases.setdefault("pubmed", aliases["pubmed_filtered"])

    for row in pins:
        license_value = row.get("license")
        if isinstance(license_value, str) and license_value.strip():
            licenses[_identity(row)].add(license_value.strip())
    for identity, source_name in source_names.items():
        if identity not in metadata:
            values = licenses[identity]
            if len(values) != 1:
                raise RegistryError(
                    f"missing or conflicting pinned licence for source {source_name}: {sorted(values)}"
                )
            metadata[identity] = {"license": next(iter(values)), "revision": identity[2]}

    pin_shards: defaultdict[tuple[tuple[str, str, str], str], list[str | None]] = defaultdict(list)
    pins_by_stem: defaultdict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for row in pins:
        identity = _identity(row)
        sha = _sha_or_none(row.get("sha256"))
        p = Path(str(row["path"]))
        names = {p.name}
        if p.parent.name:
            names.add(f"{p.parent.name}__{p.name}")
            names.add(f"{p.parent.name}__{p.stem}.parquet")
        stem = p.name
        while stem.endswith((".gz", ".json", ".parquet")):
            stem = stem.rsplit(".", 1)[0]
        names.add(f"{stem}.parquet")
        if p.parent.name:
            names.add(f"{p.parent.name}__{stem}.parquet")
        for n in names:
            pin_shards[(identity, n)].append(sha)
            pins_by_stem[Path(n).stem].add(identity)
        pins_by_stem[stem].add(identity)
        if p.parent.name:
            pins_by_stem[f"{p.parent.name}__{stem}"].add(identity)

    inventory_by_source_file: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    inventory_by_stem: defaultdict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for row in inventory:
        identity = _inventory_identity(row, aliases)
        path_value = row.get("remote_path") or row.get("path")
        if identity is None or not isinstance(path_value, str) or not path_value:
            continue
        filename = Path(path_value).name
        inventory_by_source_file[(source_names.get(identity, str(row.get("name"))), filename)].append(row)
        inventory_by_stem[Path(filename).stem].add(identity)

    ordered_sources: list[dict[str, str]] = []
    seen_sources: set[str] = set()
    shards: dict[str, dict[str, str]] = {}
    for input_file in files:
        parquet_filename, is_existing = _parquet_stem(input_file)
        stem = Path(parquet_filename).stem
        hint = _source_hint(input_file)
        if hint is not None:
            if hint in ambiguous_aliases:
                raise RegistryError(f"{input_file}: ambiguous source name {hint!r}")
            identity = aliases.get(hint)
            if identity is None:
                raise RegistryError(f"{input_file}: unrecognized source name {hint!r}")
        else:
            candidates = pins_by_stem.get(stem, set()) | inventory_by_stem.get(stem, set())
            if len(candidates) != 1:
                why = "no source candidate" if not candidates else "ambiguous source candidates"
                raise RegistryError(f"{input_file}: {why} for shard stem {stem!r}")
            identity = next(iter(candidates))

        source_name = source_names[identity]
        key = f"{source_name}/{parquet_filename}"
        if is_existing:
            inv_rows = inventory_by_source_file.get((source_name, parquet_filename), [])
            hashes = {_sha_or_none(row.get("sha256")) for row in inv_rows}
            hashes.discard(None)
            if len(hashes) > 1:
                raise RegistryError(f"{input_file}: conflicting verified inventory hashes")
            shard_sha = next(iter(hashes), None)
            if shard_sha is None:
                shard_sha = G1_EXISTING_SHA256.get((source_name, parquet_filename))
        else:
            records = pin_shards.get((identity, parquet_filename), [])
            if not records:
                records = pin_shards.get((identity, Path(input_file).name), [])
            hashes = {sha for sha in records if sha}
            if len(hashes) > 1:
                raise RegistryError(f"{input_file}: conflicting pinned hashes for {key}")
            shard_sha = next(iter(hashes), None)
            if shard_sha is None:
                inv_rows = inventory_by_source_file.get((source_name, parquet_filename), [])
                inv_hashes = {_sha_or_none(row.get("sha256")) for row in inv_rows}
                inv_hashes.discard(None)
                if len(inv_hashes) > 1:
                    raise RegistryError(f"{input_file}: conflicting verified inventory hashes")
                shard_sha = next(iter(inv_hashes), None)
                if shard_sha is None:
                    shard_sha = G1_EXISTING_SHA256.get((source_name, parquet_filename))
        if shard_sha is None:
            raise RegistryError(f"{input_file}: no pinned sha256 for {key}")

        if source_name not in seen_sources:
            source_meta = metadata.get(identity)
            if not source_meta or not source_meta.get("license") or not source_meta.get("revision"):
                raise RegistryError(f"{input_file}: missing pinned licence or revision for {source_name}")
            ordered_sources.append(
                {"name": source_name, "license": source_meta["license"], "revision": source_meta["revision"]}
            )
            seen_sources.add(source_name)
        prior = shards.get(key)
        entry = {"lfs_sha256": shard_sha}
        if prior is not None and prior != entry:
            raise RegistryError(f"{input_file}: conflicting shard registry value for {key}")
        shards[key] = entry

    return {
        "sources": ordered_sources,
        "shards": dict(sorted(shards.items())),
        "policy": dict(POLICY_V1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args(argv)
    try:
        registry = build_registry(args.files)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(args.out)
    except RegistryError as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"wrote {args.out}: {len(registry['sources'])} sources, {len(registry['shards'])} shards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
