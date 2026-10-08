#!/usr/bin/env python3
"""Local-only immutable asset catalog for verified Tensor64 archive pilots.

Metadata uses an independent local Git repository with NO remote. Compressed
bytes live in a SHA256-addressed object store. No source or object deletion.
"""
from __future__ import annotations
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid
from archive_pilot import REPO, index_tree, safe_name, sha256, verify_archive

def call(root,*args):
    return subprocess.run(["git",*args],cwd=root,check=True,capture_output=True,text=True).stdout

def safe_id(value):
    if not value or value.startswith("/") or "//" in value or "\\" in value:
        raise ValueError("invalid asset identifier")
    for part in value.split("/"):
        safe_name(part)
    return value

def checked_store(path):
    path=Path(path).expanduser().absolute()
    path=path.parent.resolve(strict=True)/path.name
    repo=REPO.resolve(strict=True)
    if path==repo or repo in path.parents or path in repo.parents:
        raise ValueError("private catalog must be outside public checkout")
    return path

@contextlib.contextmanager
def exclusive(store):
    with (store/".publisher.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(lock.fileno(),fcntl.LOCK_UN)

def catalog(root):
    path=root/"catalog"
    if not (path/".git").is_dir():
        raise RuntimeError("catalog not initialized")
    if call(path,"remote").strip():
        raise RuntimeError("private catalog must have NO Git remote")
    return path

def init(store):
    store=checked_store(store)
    if store.exists():
        raise FileExistsError("refuse to overwrite preexisting store")
    store.mkdir(mode=0o700)
    (store/"objects"/"sha256").mkdir(parents=True)
    cat=store/"catalog"
    cat.mkdir(mode=0o700)
    call(cat,"init","-q","-b","main")
    call(cat,"config","user.name","Tensor64 local asset catalog")
    call(cat,"config","user.email","tensor64-assets@local.invalid")
    (cat/"README.md").write_text(
        "# LOCAL-ONLY Tensor64 archive metadata\n\n"
        "No remote. Never publish this catalog or object store to GitHub.\n")
    call(cat,"add","README.md")
    call(cat,"commit","-qm","Initialize private metadata catalog")
    return {"store":str(store),"remote":call(cat,"remote").strip()}

def verify_pilot(pilot):
    pilot=Path(pilot).resolve(strict=True)
    manifest=json.loads((pilot/"manifest.json").read_text())
    result=json.loads((pilot/"result.json").read_text())
    if manifest.get("schema")!="tensor64.archive-pilot.v1":
        raise ValueError("unsupported pilot manifest")
    asset_id=safe_id(manifest["asset_id"])
    expected=manifest["files"]
    if index_tree(pilot/"source-copy")!=expected:
        raise ValueError("pilot source copy hash mismatch")
    blob=pilot/"payload.tar.zst"
    digest=sha256(blob)
    if digest!=result["blob_sha256"] or result.get("restore_sha256_verified") is not True:
        raise ValueError("pilot blob digest or verified state mismatch")
    with tempfile.TemporaryDirectory(prefix="t64-catalog-verify-") as tmp:
        tar=Path(tmp)/"payload.tar"
        exe=shutil.which("zstd")
        if not exe:raise RuntimeError("zstd unavailable")
        with tar.open("wb") as out:
            subprocess.run([exe,"-d","-c",str(blob)],stdout=out,check=True)
        verify_archive(tar,blob,expected,Path(tmp)/"reconstructed")
    return asset_id,manifest,result,blob,digest

def ingest(store,pilot,revision):
    store=checked_store(store)
    if not isinstance(revision,int) or revision<1:
        raise ValueError("revision must be a positive integer")
    cat=catalog(store)
    asset_id,manifest,result,blob,digest=verify_pilot(pilot)
    revision_rel=f"assets/{asset_id}/rev-{revision:08d}.json"
    with exclusive(store):
        if call(cat,"status","--porcelain").strip():
            raise RuntimeError("catalog has uncommitted metadata; audit/recover first")
        target=cat/revision_rel
        if target.exists():
            raise FileExistsError("asset revision already exists")
        obj_dir=store/"objects"/"sha256"/digest[:2]
        obj_dir.mkdir(parents=True,exist_ok=True)
        obj=obj_dir/(digest+".tar.zst")
        if obj.exists():
            if sha256(obj)!=digest:
                raise ValueError("existing content-addressed object is corrupt")
        else:
            tmp=obj_dir/("."+digest+"."+uuid.uuid4().hex+".tmp")
            try:
                shutil.copyfile(blob,tmp)
                if sha256(tmp)!=digest:raise ValueError("copy checksum mismatch")
                # Hardlink gives no-overwrite atomic publication on same volume.
                try:os.link(tmp,obj)
                except FileExistsError:
                    if sha256(obj)!=digest:raise ValueError("racing object corrupt")
            finally:
                tmp.unlink(missing_ok=True)
        target.parent.mkdir(parents=True,exist_ok=True)
        record={"schema":"tensor64.private-asset-revision.v1",
                "asset_id":asset_id,"revision":revision,"blob_sha256":digest,
                "compression":"tar+zstd19","compressed_bytes":result["compressed_bytes"],
                "pilot_manifest":manifest}
        tmp=target.with_suffix(".pending-"+uuid.uuid4().hex)
        try:
            tmp.write_text(json.dumps(record,sort_keys=True,indent=2)+"\n")
            os.replace(tmp,target)
        finally:tmp.unlink(missing_ok=True)
        # Crash between metadata publication and commit leaves untracked record;
        # refuse further ingest and require explicit manual recovery.
        call(cat,"add","--",revision_rel)
        call(cat,"commit","-qm",f"Archive {asset_id} revision {revision}")
        commit=call(cat,"rev-parse","HEAD").strip()
    return {"asset_id":asset_id,"revision":revision,"blob_sha256":digest,
            "catalog_commit":commit,"object_path":str(obj),
            "catalog_git_remote":call(cat,"remote").strip()}

def audit(store):
    store=checked_store(store)
    cat=catalog(store)
    tracked=set(call(cat,"ls-files").splitlines())
    records=[]
    for path in sorted((cat/"assets").rglob("rev-*.json")) if (cat/"assets").exists() else []:
        rel=path.relative_to(cat).as_posix()
        m=json.loads(path.read_text())
        digest=m["blob_sha256"]
        obj=store/"objects"/"sha256"/digest[:2]/(digest+".tar.zst")
        records.append({"revision_path":rel,"tracked":rel in tracked,
                        "blob_exists":obj.is_file(),
                        "blob_verified":obj.is_file() and sha256(obj)==digest})
    return {"records":records,"catalog_dirty":bool(call(cat,"status","--porcelain").strip()),
            "remote":call(cat,"remote").strip()}

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("init");a.add_argument("--store",required=True)
    a=sub.add_parser("ingest");a.add_argument("--store",required=True)
    a.add_argument("--pilot",required=True);a.add_argument("--revision",required=True,type=int)
    a=sub.add_parser("audit");a.add_argument("--store",required=True)
    a=p.parse_args()
    subprocess.run([str(REPO/"scripts/check_upstream_main_only.sh")],
                   cwd=REPO,check=True)
    if a.command=="init":result=init(a.store)
    elif a.command=="ingest":result=ingest(a.store,a.pilot,a.revision)
    else:result=audit(a.store)
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=="__main__":
    main()
