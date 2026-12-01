#!/usr/bin/env python3
"""Text transport: xz(base64(JSON)) for atomic scoped source writes.
Pack: dcx.py pack request.json
Apply: dcx.py apply ROOT BASE64
Request: {"v":1,"ops":[{"path":"relative.txt","text":"...",
 "sha256":"sha256 of UTF-8 text","previous_sha256":null}]}
Only file writes; never shells or executes transmitted commands.
"""
import base64,hashlib,json,lzma,os,subprocess,sys,tempfile
from pathlib import Path

def sha(data):
    return hashlib.sha256(data).hexdigest()

def pack(filename):
    raw=Path(filename).read_bytes()
    if len(raw)>8_388_608: raise ValueError("Request too large")
    return base64.b64encode(lzma.compress(raw,preset=6)).decode()

def decode(encoded):
    packed=base64.b64decode(encoded,validate=True)
    if len(packed)>1_048_576:raise ValueError("Payload too large")
    decoder=lzma.LZMADecompressor()
    raw=decoder.decompress(packed,max_length=8_388_609)
    if len(raw)>8_388_608 or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid or oversized xz packet")
    return json.loads(raw)

def apply(root, packet):
    root=Path(root).resolve(strict=True)
    if not root.is_dir():raise ValueError("Root is not a directory")
    request=decode(packet)
    if request.get("v")!=1 or not isinstance(request.get("ops"),list):
        raise ValueError("Unsupported packet")
    if len(request["ops"])>32:raise ValueError("Too many operations")
    receipt=[]
    for op in request["ops"]:
        if op.get("op")=="run":
            task=op.get("task")
            recipes={
              "status":["git","status","--short","--branch"],
              "diff-check":["git","diff","--check"],
              "tests":["python3","-m","unittest","discover","-s",
                       "experiments/neural_life","-p","test_*.py","-q"],
            }
            if task not in recipes or set(op)!={"op","task"}:
                raise ValueError("Only predefined command recipes allowed")
            proc=subprocess.run(recipes[task],cwd=root,capture_output=True,
                                text=True,timeout=120)
            receipt.append({"run":task,"exit":proc.returncode,
                            "stdout":proc.stdout[-2000:],
                            "stderr":proc.stderr[-2000:]})
            if proc.returncode:raise RuntimeError("Recipe failed: "+task)
            continue
        if set(op)-{"op","path","text","sha256","previous_sha256"}:

            raise ValueError("Unsupported operation")
        relative=Path(op["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Path traversal rejected")
        target=root/relative
        if not target.resolve(strict=False).is_relative_to(root):
            raise ValueError("Target outside approved root")
        for entry in (target,*target.parents):
            if entry==root.parent:break
            if entry.is_symlink():raise ValueError("Symlink rejected")
        data=op["text"].encode("utf-8")
        if sha(data)!=op["sha256"]:
            raise ValueError("SHA256 mismatch")
        old=target.read_bytes() if target.exists() else None
        if "previous_sha256" in op and (
             sha(old) if old is not None else None)!=op["previous_sha256"]:
            raise ValueError("Compare-and-swap conflict")
        if old!=data:
            target.parent.mkdir(parents=True,exist_ok=True)
            fd,tmp=tempfile.mkstemp(prefix=".dcx-",dir=target.parent)
            try:
                with os.fdopen(fd,"wb") as stream:
                    stream.write(data);stream.flush();os.fsync(stream.fileno())
                os.replace(tmp,target)
            finally:
                if os.path.exists(tmp):os.unlink(tmp)
        receipt.append({"path":op["path"],"bytes":len(data),
                        "sha256":sha(data),"changed":old!=data})
    return receipt

if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="pack":
        print(pack(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=="apply":
        print(json.dumps(apply(sys.argv[2],sys.argv[3]),ensure_ascii=False))
    else:
        raise SystemExit("Usage: dcx.py pack REQUEST.json | apply ROOT BASE64")
