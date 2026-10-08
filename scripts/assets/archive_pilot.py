#!/usr/bin/env python3
"""Non-destructive physical SC64 archive proof; NOT the production catalog.

Copies one completed capture to an outside-repo pilot, creates a deterministic
zstd-19 tar, then independently restores and SHA-256 verifies every source file.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tarfile
import time
import unicodedata

REPO = Path(__file__).resolve().parents[2]
VALID_STATES = {"archived", "complete", "failed"}

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def safe_name(s):
    if (not s or s in (".","..") or s != unicodedata.normalize("NFC",s)
        or s.endswith((" ",".")) or any(c in s for c in '\\:*?"<>|')
        or any(ord(c)<32 for c in s)):
        raise ValueError("unsafe filename: "+repr(s))
    stem=s.split(".")[0].casefold()
    if stem in ({"con","prn","aux","nul"} |
                {f"com{i}" for i in range(1,10)} |
                {f"lpt{i}" for i in range(1,10)}):
        raise ValueError("Windows reserved name: "+s)

def index_tree(root):
    root=root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("source must be a directory")
    out={}
    names=set()
    for cur, dirs, files in os.walk(root,followlinks=False):
        for name in dirs+files:
            p=Path(cur)/name
            rel=p.relative_to(root).as_posix()
            for part in PurePosixPath(rel).parts:
                safe_name(part)
            folded=rel.casefold()
            if folded in names:
                raise ValueError("case-insensitive collision: "+rel)
            names.add(folded)
            mode=p.lstat().st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise ValueError("symlink/special file forbidden: "+rel)
        for name in files:
            p=Path(cur)/name
            rel=p.relative_to(root).as_posix()
            before=p.stat()
            digest=sha256(p)
            after=p.stat()
            if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
                raise ValueError("source changed during hash: "+rel)
            out[rel]={"bytes":before.st_size,"sha256":digest,
                      "mode":stat.S_IMODE(before.st_mode)}
    return dict(sorted(out.items(),key=lambda e:e[0].encode("utf-8")))

def verify_archive(tar_path, archive, expected, output):
    out=Path(output)
    out.mkdir()
    with tarfile.open(tar_path,"r") as t:
        seen=set()
        for entry in t:
            rel=entry.name
            if rel not in expected or rel in seen or not entry.isfile():
                raise ValueError("unexpected/unsafe tar member: "+rel)
            seen.add(rel)
            p=out/rel
            p.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(entry) as src,p.open("wb") as dst:
                shutil.copyfileobj(src,dst,length=1<<20)
            p.chmod(expected[rel]["mode"])
        if seen!=set(expected):
            raise ValueError("tar missing source entries")
    if index_tree(out)!=expected:
        raise ValueError("decompressed file SHA-256 mismatch")
    return True

def pilot(source, destination, asset_id, zstd=None):
    source=Path(source).resolve(strict=True)
    destination=Path(destination).expanduser().absolute()
    destination=destination.parent.resolve(strict=True)/destination.name
    repo=REPO.resolve(strict=True)
    if destination.exists():
        raise FileExistsError("pilot destination must not already exist")
    if destination==repo or repo in destination.parents:
        raise ValueError("pilot output cannot be inside public Git checkout")
    if destination==source or source in destination.parents:
        raise ValueError("pilot output cannot be nested under source")
    meta_path=source/"metadata.json"
    if not meta_path.is_file():
        raise ValueError("physical capture metadata.json required")
    meta=json.loads(meta_path.read_text())
    state=meta.get("capture_state")
    if state not in VALID_STATES:
        raise ValueError("capture must be finalized (archived/complete/failed)")
    original=index_tree(source)
    rom=original.get("rom.z64")
    if not rom:
        raise ValueError("physical proof requires retained rom.z64")
    stated=meta.get("artifacts",{}).get("rom",{}).get("sha256")
    if stated and stated!=rom["sha256"]:
        raise ValueError("ROM digest differs from capture metadata")
    if not asset_id or asset_id.startswith("/") or ".." in asset_id.split("/"):
        raise ValueError("asset_id must be logical relative identifier")
    exe=zstd or shutil.which("zstd")
    if not exe:
        raise RuntimeError("zstd binary required")
    destination.mkdir(parents=True)
    copy=destination/"source-copy"
    shutil.copytree(source,copy,copy_function=shutil.copy2)
    if index_tree(copy)!=original:
        raise ValueError("copied physical evidence differs from source")
    manifest={"schema":"tensor64.archive-pilot.v1",
              "asset_id":asset_id,"capture_state":state,
              "provenance_rom_sha256":rom["sha256"],
              "source_path":str(source),
              "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
              "files":original,"codec":"tar+zstd","compression_level":19}
    (destination/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
    tar_path=destination/"payload.tar"
    with tarfile.open(tar_path,"w") as t:
        for rel,entry in original.items():
            info=tarfile.TarInfo(rel)
            info.size=entry["bytes"]
            info.mode=entry["mode"];info.uid=0;info.gid=0
            info.uname="";info.gname="";info.mtime=0
            with (copy/rel).open("rb") as f:
                t.addfile(info,f)
    packed=destination/"payload.tar.zst"
    start=time.monotonic()
    subprocess.run([exe,"-19","-T1","--no-progress","-f","-o",
                    str(packed),str(tar_path)],check=True,capture_output=True)
    seconds=time.monotonic()-start
    decompressed=destination/"verified.tar"
    with decompressed.open("wb") as out:
        subprocess.run([exe,"-d","-c",str(packed)],stdout=out,check=True)
    verify_archive(decompressed,packed,original,destination/"restored")
    if index_tree(source)!=original:
        raise ValueError("source changed during archive creation")
    total=sum(x["bytes"] for x in original.values())
    result={"file_count":len(original),"original_bytes":total,
            "compressed_bytes":packed.stat().st_size,
            "compression_ratio":round(total/packed.stat().st_size,3),
            "zstd19_seconds":round(seconds,3),
            "blob_sha256":sha256(packed),
            "source_unchanged":True,"restore_sha256_verified":True,
            "pilot_path":str(destination)}
    (destination/"result.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--destination",type=Path,required=True)
    ap.add_argument("--asset-id",required=True)
    args=ap.parse_args()
    # Refuse operations when the source repo is not in its main-only state.
    subprocess.run([str(REPO/"scripts/check_upstream_main_only.sh")],
                   cwd=REPO,check=True)
    print(json.dumps(pilot(args.source,args.destination,args.asset_id),
                     indent=2,sort_keys=True))

if __name__=="__main__":
    main()
