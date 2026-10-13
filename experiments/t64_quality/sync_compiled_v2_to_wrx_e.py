#!/usr/bin/env python3
"""Verified, resumable SSH/SCP transfer of private v2 corpora to WRX80 E:.

Never transfers data back to Git, never changes running CUDA processes,
never deletes original artifacts, and enforces a protected E: free-space floor.
Requires existing noninteractive SSH host authorization.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess

MIN_E_FREE_GIB=40
def sha256(p:Path)->str:
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def exec_ps(host:str,cmd:str)->str:
 ps=base64.b64encode(cmd.encode("utf-16le")).decode("ascii")
 p=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=10",
     host,"powershell.exe","-NoProfile","-NonInteractive","-EncodedCommand",ps],
    capture_output=True,text=True)
 if p.returncode:
  raise RuntimeError(f"WRX80 verification failed: {p.stderr[-800:] or p.stdout[-800:]}")
 return p.stdout.strip()
def safe_name(s:str)->str:
 if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}",s):
  raise ValueError("unsafe Windows directory or file name: "+s)
 return s
def cache(local:Path,name:str,host:str):
 name=safe_name(name)
 manifest_path=local/"build_manifest.json"
 if not manifest_path.is_file():raise ValueError("no finished compiled receipt")
 m=json.loads(manifest_path.read_text())
 if m.get("schema")!="t64-private-document-disjoint-corpus-v2":
  raise ValueError("unsupported compiled corpus receipt schema")
 inputs={}
 for filename,meta in m["files"].items():
  safe_name(filename.replace(".","_"))
  p=local/filename
  if p.is_symlink() or not p.is_file() or p.stat().st_size!=meta["bytes"] or sha256(p)!=meta["sha256"]:
   raise ValueError("local file SHA/size failed before transfer: "+filename)
  inputs[filename]=meta
 manifest_bytes=manifest_path.stat().st_size
 manifest_sha=sha256(manifest_path)
 total_bytes=sum(x["bytes"] for x in inputs.values())+manifest_bytes
 winroot="E:\\Tensor64\\corpus-cache\\compiled\\"+name
 remotepath="E:/Tensor64/corpus-cache/compiled/"+name
 preflight=f"""
$ErrorActionPreference='Stop'
$dir='{winroot}'
$free=[long](Get-PSDrive E).Free
if(Test-Path (Join-Path $dir 'build_manifest.json')) {{
 $got=(Get-FileHash -LiteralPath (Join-Path $dir 'build_manifest.json') -Algorithm SHA256).Hash.ToLower()
 if($got -ne '{manifest_sha}'){{throw 'existing E: manifest differs, not overwriting'}}
 Write-Output 'EXISTING_SAME_RECEIPT'
}} else {{
 if($free -lt {total_bytes}+{MIN_E_FREE_GIB}GB) {{ throw 'E: free-space floor would be breached' }}
 New-Item -ItemType Directory -Force -Path $dir | Out-Null
 Write-Output 'ADMITTED'
}}
"""
 status=exec_ps(host,preflight)
 print("REMOTE_PRECHECK",status,flush=True)
 if "EXISTING_SAME_RECEIPT" in status:
  final_verify(host,winroot,inputs,manifest_sha)
  print("REMOTE_VERIFIED_REUSE",name,len(inputs),total_bytes,flush=True)
  return
 for filename,meta in inputs.items():
  dst=winroot+"\\"+filename
  probe=f"""
$ErrorActionPreference='Stop'
$p='{dst}'
if(Test-Path -LiteralPath $p){{
 if((Get-Item -LiteralPath $p).Length -ne {meta['bytes']}){{throw 'existing file length differs'}}
 if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() -ne '{meta['sha256']}'){{throw 'existing file SHA differs'}}
 Write-Output 'VALID'
}}else{{Write-Output 'MISSING'}}
"""
  r=exec_ps(host,probe)
  if "VALID" in r:continue
  part=remotepath+"/"+filename+".part"
  subprocess.run(["scp","-q","-o","BatchMode=yes","-o","ConnectTimeout=10",
       str(local/filename),host+":"+part],check=True)
  rename=f"""
$ErrorActionPreference='Stop'
$p='{dst}.part'
if((Get-Item -LiteralPath $p).Length -ne {meta['bytes']}){{throw 'transferred file length mismatch'}}
if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() -ne '{meta['sha256']}'){{throw 'transferred file SHA mismatch'}}
Move-Item -LiteralPath $p -Destination '{dst}' -ErrorAction Stop
"""
  exec_ps(host,rename)
  print("SHA_VERIFIED_TRANSFER",filename,meta["bytes"],flush=True)
 subprocess.run(["scp","-q","-o","BatchMode=yes",str(manifest_path),
    host+":"+remotepath+"/build_manifest.json.part"],check=True)
 finish=f"""
$ErrorActionPreference='Stop'
$p='{winroot}\\build_manifest.json.part'
if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() -ne '{manifest_sha}'){{throw 'receipt copy mismatch'}}
Move-Item -LiteralPath $p -Destination '{winroot}\\build_manifest.json' -ErrorAction Stop
"""
 exec_ps(host,finish)
 final_verify(host,winroot,inputs,manifest_sha)
 print("REMOTE_VERIFIED_NEW",name,len(inputs),total_bytes,flush=True)
def final_verify(host:str,winroot:str,files:dict,receipt_sha:str):
 # Read the receipt on Windows so the SSH command stays well below cmd.exe 8191-char limit.
 script=f"""$ErrorActionPreference='Stop'
$dir='{winroot}'
$receipt=Join-Path $dir 'build_manifest.json'
if((Get-FileHash -LiteralPath $receipt -Algorithm SHA256).Hash.ToLower() -ne '{receipt_sha}'){{throw 'manifest corrupt'}}
$m=Get-Content -LiteralPath $receipt -Raw | ConvertFrom-Json
foreach($entry in $m.files.PSObject.Properties){{
 $p=Join-Path $dir $entry.Name
 if((Get-Item -LiteralPath $p).Length -ne [long]$entry.Value.bytes){{throw 'cache byte mismatch'}}
 if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() -ne $entry.Value.sha256){{throw 'cache SHA mismatch'}}
}}
Write-Output 'ALL_FILES_SHA_VERIFIED'
"""
 if "ALL_FILES_SHA_VERIFIED" not in exec_ps(host,script):
  raise ValueError("WRX80 did not certify all files")
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--local",type=Path,required=True)
 p.add_argument("--name",type=str,required=True)
 p.add_argument("--host",default="WRX80")
 a=p.parse_args()
 cache(a.local,a.name,a.host)
if __name__=="__main__":main()
