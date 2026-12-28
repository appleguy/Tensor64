"""Import pre-tokenized N1 documents into the upstream Megatron index format.

The two frozen catalogs define eligibility. Only complete documents enter the
native packer. This importer never builds model windows or chooses bins.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from n1stack.manifest import file_sha256 as digest

import numpy as np

from . import CONTEXT
from .corpus import (GLOBAL_ROWS, HOLDOUT_SHA, SOURCES, SOURCE_SHA, TOKENIZER_SHA,
                     _read, _sync, held_digests, streams)
from .documents import iter_documents
from .megatron import VERSION, PACKING, MegatronRows, build_dataset, index_documents, checked_options

MIX = {"fineweb": 14238884, "dclm": 11851516, "cosmopedia": 3390537, "finephrase": 1879063}
SHUFFLE = 181218
# optional sources beside the four frozen domains (long run, owner 12-23); the total row count never changes
EXTRAS = ("chat", "facts")


def exclusions(source, catalog, manifest, work):
    blocked = set()
    for key in ("old", "eval"):
        unique = set()
        count = 0
        for s in streams(source, catalog):
            ids = (held_digests(s) if key == "eval" else
                   (d.digest for d in iter_documents(s.tokens,s.start,s.end)))
            for value in ids:
                unique.add(bytes.fromhex(value))
                count += 1
        d = manifest["dedup"]
        if len(unique) != d[key+"_hash_set_size"] or count != d[
                "old_cut_docs_hashed" if key == "old" else "eval_docs_hashed"]:
            raise ValueError("evaluation or old-cut exclusion inventory differs")
        with (work/(key+".sha256bin")).open("xb") as f:
            f.writelines(sorted(unique))
        blocked.update(unique)
    return blocked


def eligible(tokens, region, blocked, seen, keys):
    """Keep the catalog's exclusion intervals and first eligible copy of each document."""
    ranges = region["eval_exclusions"]
    start, stop = region["start"], region["stop"]
    if not (0 <= start < stop <= len(tokens)):
        raise ValueError("missing source tokens")
    count = accepted = total = 0
    for doc in iter_documents(tokens,start,stop):
        count += 1
        if any(a <= doc.stop and doc.start < b for a,b in ranges):
            continue
        fingerprint = bytes.fromhex(doc.digest)
        if fingerprint in blocked or fingerprint in seen:
            continue
        seen.add(fingerprint)
        keys.write(fingerprint)
        accepted += 1
        total += doc.stop-doc.start
        yield tokens[doc.start:doc.stop+1]
    if (count,accepted,total) != (region["docs_seen"],region["docs_accepted"],region["accepted_tokens"]):
        raise ValueError(f"source counts differ for {region['name']}: {count}, {accepted}, {total}")


def source_documents(name, manifest, blocked, seen, keys, raw):
    for region in manifest["ranges"]:
        if region["name"] != name:
            continue
        path = Path(region["source"])
        stamp = path.stat()
        tokens = np.memmap(path, dtype="<u2", mode="r")
        left, right = region["start"], region["stop"]
        sha = hashlib.sha256(memoryview(tokens[left:right]).cast("B")).hexdigest()
        raw.append(dict(domain=name,start=left,stop=right,sha256=sha))
        yield from eligible(tokens,region,blocked,seen,keys)
        after = path.stat()
        if (stamp.st_ino,stamp.st_size,stamp.st_mtime_ns) != (after.st_ino,after.st_size,after.st_mtime_ns):
            raise ValueError("source changed during import")


def build(source, catalog, destination):
    plan = _read(catalog, HOLDOUT_SHA)
    if (plan["mix_counts"] != MIX or plan["shuffle_seed"] != SHUFFLE
            or plan["tokenizer_sha256"] != TOKENIZER_SHA or plan["dedup"]["old_cut_manifest_sha256"] != SOURCE_SHA):
        raise ValueError("wrong tokenizer, catalog or domain mix")
    work = destination.with_name(destination.name+".partial")
    if os.path.lexists(destination) or destination.parent.resolve() != destination.parent:
        raise FileExistsError("use a fresh absolute destination with real parents")
    work.mkdir(mode=0o700)
    blocked = exclusions(source, catalog, plan, work)
    seen, raw, parts = set(), [], {}
    with (work/"documents.sha256bin").open("xb") as keys:
        for name in SOURCES:
            docs = source_documents(name,plan,blocked,seen,keys,raw)
            parts[name] = index_documents(work/name, docs)
            if parts[name]["tokens"] < MIX[name]*CONTEXT+1:
                raise ValueError("blend requires another epoch")
            print(name,parts[name],flush=True)
    if len(seen) != plan["dedup"]["seen_cut_doc_hashes"] or len(raw) != len(plan["ranges"]):
        raise ValueError("incorrect retained-document inventory")
    hashes = {}
    for file in sorted(work.iterdir()):
        _sync(file)
        hashes[file.name] = digest(file)
    info = dict(format=PACKING, version=VERSION, context=CONTEXT, rows_per_step=GLOBAL_ROWS,
                steps=sum(MIX.values())//GLOBAL_ROWS, rows=sum(MIX.values()), mix=MIX, seed=SHUFFLE,
                tokenizer_sha256=TOKENIZER_SHA, catalog_sha256=HOLDOUT_SHA, excluded_sha256=SOURCE_SHA,
                sources=raw, indices=parts, files=hashes)
    record = work/"manifest.json"
    record.write_text(json.dumps(info,sort_keys=True,indent=2)+"\n")
    _sync(record)
    _sync(work)
    work.rename(destination)
    _sync(destination.parent)
    return digest(destination/"manifest.json")


def blend(extra_rows):
    """Row counts per source. Extra sources take their rows from the four domains in proportion."""
    if any(k not in EXTRAS or type(n) is not int or n <= 0 for k,n in extra_rows.items()):
        raise ValueError("unknown extra source")
    total = sum(MIX.values())
    left = total-sum(extra_rows.values())
    mix = {k: v*left//total for k,v in MIX.items()}
    mix["fineweb"] += left-sum(mix.values())
    mix.update({k: extra_rows[k] for k in EXTRAS if k in extra_rows})
    return mix


def mix_of(manifest):
    mix = blend({k: v for k,v in manifest["mix"].items() if k not in MIX})
    if mix != manifest["mix"]:
        raise ValueError("wrong source mix")
    return mix


def extend(base, extras, destination):
    """New data directory: hard links to the frozen domains plus {name: (prefix, rows)}."""
    manifest = json.loads((base/"manifest.json").read_text())
    if set(manifest["mix"]) != set(MIX):
        raise ValueError("extend the four-domain base only")
    mix = blend({name: rows for name,(_,rows) in extras.items()})
    work = destination.with_name(destination.name+".partial")
    if os.path.lexists(destination) or destination.parent.resolve() != destination.parent:
        raise FileExistsError("use a fresh absolute destination with real parents")
    work.mkdir(mode=0o755)
    for name in manifest["files"]:
        os.link(base/name, work/name)
    for name,(prefix,rows) in extras.items():
        sizes = {}
        for suffix in (".bin",".idx"):
            target = work/(name+suffix)
            with open(str(prefix)+suffix,"rb") as src, target.open("xb") as out:
                while block := src.read(1<<24):
                    out.write(block)
            _sync(target)
            manifest["files"][name+suffix] = digest(target)
            sizes[suffix] = target.stat().st_size
        from megatron.core.datasets.indexed_dataset import IndexedDataset
        native = IndexedDataset(str(work/name))
        manifest["indices"][name] = dict(documents=len(native), tokens=sizes[".bin"]//2)
    manifest["mix"] = mix
    record = work/"manifest.json"
    record.write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
    _sync(record)
    _sync(work)
    work.rename(destination)
    _sync(destination.parent)
    verify(destination, manifest, deep=False)
    return digest(destination/"manifest.json")


def verify(directory, manifest, *, deep):
    """Bind every native source. Training always checks their actual bytes."""
    mix = mix_of(manifest)
    files = {domain+suffix for domain in mix for suffix in (".bin",".idx")}
    files |= {name+".sha256bin" for name in ("old","eval","documents")}
    expected = dict(format=PACKING, version=VERSION, context=CONTEXT, rows_per_step=GLOBAL_ROWS,
                    steps=sum(MIX.values())//GLOBAL_ROWS, rows=sum(MIX.values()), seed=SHUFFLE,
                    tokenizer_sha256=TOKENIZER_SHA, catalog_sha256=HOLDOUT_SHA, excluded_sha256=SOURCE_SHA)
    if (any(manifest.get(k) != v for k,v in expected.items())
            or set(manifest["files"]) != files
            or set(manifest["indices"]) != set(mix)
            or len(manifest["sources"]) != 5
            or directory.resolve() != directory
            or {p.name for p in directory.iterdir()} != files | {"manifest.json"}):
        raise ValueError("wrong Megatron source manifest or directory")
    for name, sha in manifest["files"].items():
        path = directory/name
        if (path.is_symlink() or not path.is_file() or path.stat().st_size == 0 or
                not isinstance(sha,str) or len(sha) != 64 or (deep and digest(path) != sha)):
            raise ValueError("changed indexed input "+name)
    for domain, rows in mix.items():
        n = manifest["indices"][domain]["tokens"]
        if n < rows*CONTEXT+1 or (directory/(domain+".bin")).stat().st_size != 2*n:
            raise ValueError("wrong native source length or repeated epoch")
    if sum(manifest["indices"][k]["documents"] for k in MIX) != 9582001:
        raise ValueError("unexpected unique document count")


def open_rows(directory, info, cache):
    """No valid/test split here. Comparison panels are independent, frozen files."""
    if any((info.get("packing") != PACKING, info["carry"] != 0, info["context"] != CONTEXT,
            info["global_rows"] != GLOBAL_ROWS, info.get("order") != "native-shuffle",
            info.get("eos_inputs") != "exclude-from-routing",
            type(info["random_seed"]) != int, not 0 <= info["random_seed"] < 2**32)):
        raise ValueError("wrong Megatron dataset options")
    mix = mix_of(json.loads((directory/"manifest.json").read_text()))
    names = list(SOURCES)+[k for k in EXTRAS if k in mix]
    dataset = build_dataset([directory/s for s in names], [mix[s] for s in names],
                            cache=cache, seed=info["random_seed"], options=checked_options(info["megatron"]))
    swaps = None
    if "educational_mix" in info:
        from .educational import substitutions
        plan = info["educational_mix"]
        swaps = substitutions(plan, base_sha=digest(directory / "manifest.json"),
                              start=plan["start"], stop=plan["stop"], rows=sum(MIX.values()))
    return MegatronRows(dataset, sum(MIX.values()), substitutions=swaps)


if __name__ == "__main__" and "--extend" in sys.argv:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extend", type=Path, required=True, help="four-domain base directory")
    parser.add_argument("--source", action="append", required=True, help="name=prefix=rows")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extras = {n: (Path(p), int(r)) for n,p,r in (x.split("=") for x in args.source)}
    print(extend(args.extend, extras, args.output))
elif __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("excluded", "catalog", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    print(build(args.excluded,args.catalog,args.output))
