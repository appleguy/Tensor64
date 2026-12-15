"""Host faults in the guest producer, capture parser and layout. No hardware."""
from pathlib import Path
import json
import os
import subprocess as sp
import sys
import tempfile
import uuid

from layout import BASE, OFFSET, digest, image, validate
from score_boundary import verify, check


def reject(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError("negative control was accepted")


def main():
    assert __debug__
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        path = tmp / "boundary.z64"
        program = b"\x80\x37\x12\x40" + b"PIB,START,1,E3fix-ceea59df," + bytes(4096)
        rom = image(program)
        path.write_bytes(rom)
        for pos in (0, OFFSET, OFFSET + 131072, OFFSET + 0x100000, len(rom)-1):
            bad = bytearray(rom)
            bad[pos] ^= 1
            reject(validate,bad)
        reject(validate,rom[:-1])
        reject(image,program+bytes(OFFSET))
        exe = tmp / "probe"
        flags = ["-fsanitize=address,undefined","-fno-sanitize-recover=all"] if "--sanitize" in sys.argv else []
        sp.run(["cc","-O2","-std=c11","-Wall","-Wextra","-Werror","-DPROBE_HOST", *flags,
                str(here/"main.c"),"-o",str(exe)],check=True,cwd=tmp,timeout=45)
        logs={}
        positives={"clean":(0,0,0),"other":(0,0,1),"high":(1,0,0),"low":(0,1,0),
                   "both":(1,1,0),"dropped":(1,1,1),"far":(0,0,1)}
        negatives=("timeout","after","before","state","overflow","restore","profile")
        for name in [*positives,*negatives]:
            r=sp.run([str(exe)],env=dict(os.environ,PIB_TEST=name),cwd=tmp,
                     capture_output=True,text=True,timeout=25)
            assert not r.stderr,(name,r.stderr[:160])
            logs[name]=r.stdout.splitlines()
            lines=logs[name]
            if name in negatives:
                assert r.returncode==1 and lines[-1].startswith("PIB,DONE,1,0,0,"),name
                reject(verify,lines,rom)
            else:
                assert r.returncode==0,name
                a=verify(lines,rom)
                assert a["raw_clean"]==(name=="clean")
                totals=tuple(sum(r[k] for r in a["rows"]) for k in ["r1","b1","other"])
                assert totals==positives[name],(name,totals)
                assert a["bad_words"]==int(name!="clean")+int(name=="dropped")
                if name=="far":assert next(r for r in a["rows"] if r["bad_words"])["far"]==1
        lines=logs["dropped"]
        reject(verify,lines[1:],rom)
        reject(verify,lines[:-1],rom)
        reject(verify,lines+[lines[-1]],rom)
        reject(verify,lines[0:2]+lines[3:],rom)
        reject(verify,[lines[0],lines[2],lines[1]]+lines[3:],rom)
        reject(verify,[*lines,"T64BENCH,CRASH"],rom)
        mutations=0
        for kind,fields in (("G",8),("D",11),("X",5),("DONE",8)):
            i=next(i for i,s in enumerate(lines) if s.startswith("PIB,"+kind+","))
            for col in range(2,fields+2):
                chunks=lines[i].split(",")
                v=chunks[col]
                chunks[col]=("00000001" if v=="00000000" else "00000000") if len(v)==8 else ("1" if v=="0" else "0")
                if kind=="D" and col==7:chunks[col]="0"
                changed=list(lines)
                changed[i]=",".join(chunks)
                reject(verify,changed,rom)
                mutations+=1
        log=tmp/"physical.txt"
        session=str(uuid.uuid4())
        log.write_text("\n".join(["T64RUNNER,SESSION,id="+session,"ROM_SHA256="+digest(rom)]+logs["clean"])+"\n")
        assert check(log,path,session)["raw_clean"]
        reject(check,log,path)
        reject(check,log,path,str(uuid.uuid4()))
        log.write_text("EMU Ares, Vulkan ICDs disabled\nROM_SHA256="+digest(rom)+"\n"+"\n".join(logs["clean"])+"\n")
        assert check(log,path)["evidence"]=="EMU"
        reject(check,log,path,session)
        print(json.dumps(dict(host=True,sanitized=bool(flags),layout=7,guest_traces=len(positives),
                              guest_faults=len(negatives),field_mutations=mutations,framing=6,bindings=5)))


if __name__ == "__main__":
    main()
