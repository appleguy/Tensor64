"""Host arithmetic checks plus optional pinned transcript mutation tests."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest


def local(name):
    path=Path(__file__).with_name(name+".py")
    spec=importlib.util.spec_from_file_location("gqa_"+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_extract():
    # Emulate only the integer accumulator algebra, independent of the assembler.
    # Cover both signs, every low-limb carry and both boundaries.
    edge=128*128*32767
    d=np.concatenate([np.arange(-65536,65536,dtype="i8"),np.arange(edge-256,edge+1),
                      np.arange(-edge,-edge+257),
                      np.random.default_rng(6070521).integers(-edge,edge+1,size=65536)])
    a=d*512
    assert np.abs(a).max()<2**39
    lo=(a&65535)*128>>16
    md=((a>>16)&65535)*128
    hi=(a>>32)*128<<16
    np.testing.assert_array_equal((hi+md+lo).astype("i4"),d)


def test_lpvs():
    chunk=local("schedule").chunk
    for first in (8,16):
        lines=list(chunk(first))
        assert len(lines)==128
        live={}
        for j,line in enumerate(lines):
            op,dst,src,elem,*rest=line.replace(",","").split()
            if op=="lpv":
                assert rest==["t4"] and src=="0"
                assert dst not in live
                live[dst]=(j,int(elem)//8)
            else:
                assert (op,dst)==("vmacf","$v29")
                step,index=live.pop(src)
                assert j-step>=4 and elem==f"$v{first+index//8:02d}.e{index%8}"
        assert live=={}


def test_extremes():
    generate=local("generate")
    data=list(generate.extremes())
    assert len(data)==4 and all(len(x)==19728 for x in data)
    qk=np.frombuffer(data[0],">i4",256,17160).reshape(2,128)
    assert (qk[0]==-8191*128*64).all() and (qk[1]==8191*128*64).all()
    av=np.frombuffer(data[0],">i4",128,18704).reshape(2,64)
    assert (av[:,::2]==-32767*128*128).all() and (av[:,1::2]==32767*128*127).all()


def test_log_rejects(tmp_path):
    if not os.environ.get("T64_GQA_EMU"):
        pytest.skip("supply a captured Ares directory")
    src=Path(os.environ["T64_GQA_EMU"])
    log=src/"functional.log"
    rom=src/"l1_gqa_probe.z64"
    check=local("score_gqa").check
    assert check(log,rom)["checks"]==384
    raw=log.read_text()
    row=next(s for s in raw.splitlines() if s.startswith("GQAX,R,"))
    invalid=tmp_path/"gqa-mutated-20261212.log"
    for index,bad in [(2,"2"),(11,"0"),(13,"000f0405"),(14,"0"),(15,"c"),
                      *((i,"1") for i in range(16,22)),(22,"12345678")]:
        fields=row.split(",")
        fields[index]=bad
        invalid.write_text(raw.replace(row,",".join(fields),1))
        with pytest.raises(ValueError):
            check(invalid,rom)
    for value in ("",row+"\n"+row):
        invalid.write_text(raw.replace(row,value,1))
        with pytest.raises(ValueError):
            check(invalid,rom)
    with pytest.raises(ValueError):
        check(log,rom,console_session="reject-emu")


def test_appends_are_bound_to_rom(tmp_path):
    if not os.environ.get("T64_GQA_EMU"):
        pytest.skip("supply a captured Ares directory")
    src=Path(os.environ["T64_GQA_EMU"])
    rom=src/"l1_gqa_probe.z64"
    log=src/"functional.log"
    check=local("score_gqa").check
    rows=check(log,rom).get("writes",[])
    raw=log.read_text()
    invalid=tmp_path/"gqa-write-mutated-20261212.log"
    if b"GQAX,WRITE," not in rom.read_bytes():
        assert not rows
        invalid.write_text(raw+"GQAX,WRITE,1\n")
        with pytest.raises(ValueError):
            check(invalid,rom)
        return
    assert len(rows)==20 and sum(w["positions"] for w in rows)==1920
    row=next(s for s in raw.splitlines() if s.startswith("GQAX,WRITE,"))
    for idx,value in [(2,"3"),(3,"1"),(4,"128"),(6,"0"),(9,"000f0405"),(10,"0"),(11,"c"),(12,"00000000")]:
        fields=row.split(",")
        fields[idx]=value
        invalid.write_text(raw.replace(row,",".join(fields),1))
        with pytest.raises(ValueError):
            check(invalid,rom)
    invalid.write_text("\n".join(s for s in raw.splitlines() if not s.startswith("GQAX,WRITE,")))
    with pytest.raises(ValueError):
        check(invalid,rom)


def test_command_pipeline(tmp_path):
    if not os.environ.get("T64_GQA_EMU"):
        pytest.skip("supply a captured Ares directory")
    src=Path(os.environ["T64_GQA_EMU"])
    rom=src/"l1_gqa_probe.z64"
    log=src/"functional.log"
    check=local("score_gqa").check
    rows=check(log,rom).get("chain",[])
    raw=log.read_text()
    invalid=tmp_path/"gqa-chain-mutated-20261212.log"
    if b"GQAX,CHAIN," not in rom.read_bytes():
        assert not rows
        return
    assert len(rows)==144
    assert sum(x["launches"] for x in rows)==1056
    row=next(s for s in raw.splitlines() if s.startswith("GQAX,CHAIN,0,0,2,"))
    for idx,value in [(2,"3"),(3,"1"),(4,"0"),(5,"8"),(8,"0"),(12,"0"),(14,"000f0405"),
                      (15,"0"),(16,"c"),(17,"1"),(18,"1"),(19,"00000000")]:
        fields=row.split(",")
        fields[idx]=value
        invalid.write_text(raw.replace(row,",".join(fields),1))
        with pytest.raises(ValueError):
            check(invalid,rom)
    invalid.write_text(raw.replace(row,"",1))
    with pytest.raises(ValueError):
        check(invalid,rom)


def test_live_prefix(tmp_path):
    if not os.environ.get("T64_GQA_EMU"):
        pytest.skip("supply a captured Ares directory")
    src=Path(os.environ["T64_GQA_EMU"])
    log=src/"functional.log"
    rom=src/"l1_gqa_probe.z64"
    image=rom.read_bytes()
    score=local("score_gqa")
    records=score.check(log,rom).get("live",[])
    if b"GQAX,LIVE," not in image:
        assert not records
        return
    k=image.index(score.MAGIC)
    data=image[k:k+score.ROW*16]
    assert local("generate").live_pin(data)==score.LIVE_PIN
    assert len(records)==512 and len({(t["length"],t["arm"]) for t in records})==512
    raw=log.read_text()
    row=next(x for x in raw.splitlines() if x.startswith("GQAX,LIVE,1,0,1,"))
    invalid=tmp_path/"gqa-live-mutated-20261212.log"
    for idx,value in [(2,"0"),(3,"1"),(4,"3"),(5,"7"),(8,"0"),(12,"0"),(14,"000f0405"),
                      (15,"0"),(16,"c"),(17,"1"),(18,"1"),(19,"00000000")]:
        fields=row.split(",")
        fields[idx]=value
        invalid.write_text(raw.replace(row,",".join(fields),1))
        with pytest.raises(ValueError):
            score.check(invalid,rom)
    invalid.write_text(raw.replace(row,"",1))
    with pytest.raises(ValueError):
        score.check(invalid,rom)


def test_prefix_schedule():
    sc=local("schedule")
    emitted=list(sc.short())
    for count in range(1,17):
        ops=[]
        for line in emitted:
            if "vmacf" in line:
                ops.append(line)
                if len(ops)==count*8:
                    break
        assert ops==[line for r in (8,16) for line in sc.chunk(r) if "vmacf" in line][:8*count]
    cuts=[i for i,line in enumerate(emitted) if "beqz" in line]
    assert [sum("vmacf" in x for x in emitted[:i+2]) for i in cuts]==list(range(8,128,8))
    assert all("vmacf" in emitted[i+1] for i in cuts)
