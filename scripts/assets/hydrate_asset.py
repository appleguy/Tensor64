#!/usr/bin/env python3
"""Verified read-through hydration of immutable local Tensor64 asset revisions.

Decompresses into an external Mac-owned cache, never into public Git checkout.
No automatic eviction: existing cached revisions are always hash-verified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import uuid
from archive_pilot import REPO, index_tree, safe_name, sha256
from private_catalog import checked_store, catalog, exclusive, safe_id

DEFAULT_QUOTA=100*1024**3

def tree_id(files):
    data=json.dumps(files,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()

def inspect_manifest(files):
    seen=set()
    for rel, entry in files.items():
        if not rel or rel.startswith("/") or "\\" in rel:
            raise ValueError("unsafe manifest path")
        parts=rel.split("/")
        for part in parts:safe_name(part)
        key=rel.casefold()
        if key in seen:raise ValueError("case-colliding manifest files")
        seen.add(key)
        if entry.get("bytes", -1)<0 or len(entry.get("sha256",""))!=64:
            raise ValueError("invalid manifest file record")
        if not isinstance(entry.get("mode"),int):
            raise ValueError("missing mode")
    return sum(entry["bytes"] for entry in files.values())

def hydrate(store,asset_id,revision,quota_bytes=DEFAULT_QUOTA):
    store=checked_store(store)
    cat=catalog(store)
    asset_id=safe_id(asset_id)
    if not isinstance(revision,int) or revision<1:
        raise ValueError("revision must be positive")
    rel=f"assets/{asset_id}/rev-{revision:08d}.json"
    record_path=cat/rel
    if not record_path.is_file():
        raise FileNotFoundError("revision missing from local-only catalog")
    # Do not serve unpublished/orphan metadata.
    subprocess.run(["git","ls-files","--error-unmatch",rel],
                   cwd=cat,check=True,capture_output=True)
    record=json.loads(record_path.read_text())
    if record["asset_id"]!=asset_id or record["revision"]!=revision:
        raise ValueError("catalog revision identity mismatch")
    expected=record["pilot_manifest"]["files"]
    logical_bytes=inspect_manifest(expected)
    if logical_bytes>quota_bytes:
        raise ValueError("revision exceeds cache quota")
    digest=record["blob_sha256"]
    if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid blob hash")
    object_path=store/"objects"/"sha256"/digest[:2]/(digest+".tar.zst")
    if not object_path.is_file() or sha256(object_path)!=digest:
        raise ValueError("missing or corrupt content-addressed archive")
    ident=tree_id(expected)
    parent=store/"cache"/"trees"
    parent.mkdir(parents=True,exist_ok=True)
    target=parent/ident
    # Readers/writers on Mac only, coordinate publication with the catalog
    # writer's existing lock. Never hydrate via Windows on shared Git folders.
    with exclusive(store):
        if target.exists():
            if index_tree(target)!=expected:
                raise ValueError("cached asset is corrupt; explicit repair needed")
            return {"path":str(target),"cache_hit":True,"tree_sha256":ident,
                    "asset_id":asset_id,"revision":revision}
        usage=sum(p.stat().st_size for p in parent.rglob("*") if p.is_file())
        if usage+logical_bytes>quota_bytes:
            raise ValueError("no-eviction cache quota exceeded")
        if shutil.disk_usage(parent).free<logical_bytes+64*1024*1024:
            raise OSError("insufficient free disk for verified hydration")
        tmp=parent/("."+ident+"."+uuid.uuid4().hex+".pending")
        tmp.mkdir()
        exe=shutil.which("zstd")
        if not exe:raise RuntimeError("zstd unavailable")
        proc=subprocess.Popen([exe,"-d","-c",str(object_path)],
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            seen=set()
            with tarfile.open(fileobj=proc.stdout,mode="r|") as tar:
                for member in tar:
                    rel=member.name
                    if rel not in expected or rel in seen or not member.isfile():
                        raise ValueError("unknown, duplicate or non-file tar member")
                    seen.add(rel)
                    record_file=expected[rel]
                    path=tmp/rel
                    path.parent.mkdir(parents=True,exist_ok=True)
                    h=hashlib.sha256()
                    n=0
                    with tar.extractfile(member) as src,path.open("wb") as out:
                        while chunk:=src.read(1<<20):
                            n+=len(chunk);h.update(chunk);out.write(chunk)
                    if n!=record_file["bytes"] or h.hexdigest()!=record_file["sha256"]:
                        raise ValueError("hydrated member checksum mismatch: "+rel)
                    path.chmod(record_file["mode"])
                if seen!=set(expected):
                    raise ValueError("archive missing expected members")
            if proc.wait()!=0:
                raise ValueError("zstd decompressor failed: "+proc.stderr.read().decode(errors="replace")[:200])
            if index_tree(tmp)!=expected:
                raise ValueError("full-tree revalidation failed")
            os.replace(tmp,target)
        except BaseException:
            proc.kill() if proc.poll() is None else None
            proc.wait()
            shutil.rmtree(tmp,ignore_errors=True)
            raise
        finally:
            if proc.stdout:proc.stdout.close()
            if proc.stderr:proc.stderr.close()
        return {"path":str(target),"cache_hit":False,"tree_sha256":ident,
                "asset_id":asset_id,"revision":revision}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store",required=True)
    ap.add_argument("--asset-id",required=True)
    ap.add_argument("--revision",type=int,required=True)
    ap.add_argument("--quota-bytes",type=int,default=DEFAULT_QUOTA)
    args=ap.parse_args()
    subprocess.run([str(REPO/"scripts/check_upstream_main_only.sh")],
                   cwd=REPO,check=True)
    print(json.dumps(hydrate(args.store,args.asset_id,args.revision,
                             args.quota_bytes),indent=2,sort_keys=True))
if __name__=="__main__":
    main()
