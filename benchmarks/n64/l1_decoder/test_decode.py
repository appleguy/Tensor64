"""Tiny public decoder protocol tests. No ROM, checkpoints or private traces."""
import json
from zlib import crc32
import pytest
from benchmarks.n64.l1_decoder import score_decode as score


def receipt(tmp_path, monkeypatch):
    rom = tmp_path/"tiny.z64"
    data = tmp_path/"manifest.json"
    log = tmp_path/"guest.log"
    rom.write_bytes(b"example")
    doc = {"capsule":"ab"*32,"routes":[[[2,3]]*15],"valid_rows":[0],"c13":[0],"top":[12],"crc":[7]}
    data.write_text(json.dumps(doc))
    monkeypatch.setattr(score,"media_check",lambda a,b:doc)
    lines = [
        "ROM_SHA256="+score.sha(rom.read_bytes()),
        "T64RUNNER,SESSION,id=fixture",
        "LDEC,START,1,E3fix-ceea59df,"+score.sha(data.read_bytes())+","+doc["capsule"]+",c,8,1",
        "LDEC,ARENA,59330,6ee1c0,b0000,73e1c0,56128,1",
        "LDEC,COLD,400,3071240,f0305,f0305,3071240,0,1",
        f"LDEC,T,0,100,50,20,7,544,27803392,219,13737984,0,0,00000007,{crc32(bytes([2,3])*15):08x},12,1",
        "LDEC,P,0,3071240,f0305,f0305,3071240,0",
        "LDEC,DONE,1,1,1",
    ]
    log.write_text("\n".join(lines)+"\n")
    return log,rom,data


def test_decode_receipt(tmp_path,monkeypatch):
    args=receipt(tmp_path,monkeypatch)
    assert score.check(*args)["evidence"]=="EMU"
    assert score.check(*args,"fixture")["evidence"]=="PHYS"
    with pytest.raises(ValueError):
        score.check(*args,"other")


@pytest.mark.parametrize("word,new",[
    ("f0305","f0405"),("3071240,0","3071241,0"),("00000007","00000006"),
    ("E3fix-ceea59df","E3fix-placeholder"),("13737984","13737976"),
    ("544,27803392","543,27803392"),("59330","b0001"),
    ("219","220"),("DONE,1,1","DONE,1,0"),("P,0","P,1"),
    ("LDEC,P,0","T64BENCH,CRASH\nLDEC,P,0"),("56128","196609"),
    ("LDEC,COLD,400","LDEC,COLD,0"),("LDEC,T,0","LDEC,T,1"),
    ("7,544","0,544"),(",12,1\n",",11,1\n"),("c,8,1","c,a,1"),
])
def test_decode_mutation(tmp_path,monkeypatch,word,new):
    args=receipt(tmp_path,monkeypatch)
    log=args[0]
    lines=log.read_text()
    assert word in lines
    log.write_text(lines.replace(word,new))
    with pytest.raises(ValueError):
        score.check(*args,"fixture")


def test_gqa_service(tmp_path, monkeypatch):
    args = receipt(tmp_path, monkeypatch)
    log = args[0]
    text = (log.read_text().replace("c,8,1\n", "c,8,1,1,1\n")
            .replace("56128,1", "67520,1")
            .replace("LDEC,DONE", "LDEC,A,0,17,166656,126,1\nLDEC,DONE"))
    log.write_text(text)
    guest = score.check(*args, "fixture")
    assert guest["pipeline"] and guest["gqa_rsp"]
    assert guest["tokens"][0]["att_bytes"] == 166656
    for old, new in (("166656", "166655"), ("126,1", "125,1"), ("126,1", "126,18"),
                     ("A,0", "A,1"), ("1,1,1\nLDEC,ARENA", "1,1,0\nLDEC,ARENA"),
                     ("LDEC,A,0,17,166656,126,1\n", "")):
        assert old in text
        log.write_text(text.replace(old, new))
        with pytest.raises(ValueError):
            score.check(*args, "fixture")
