"""Tiny public decoder protocol tests. No ROM, checkpoints or private traces."""
import json
from zlib import crc32
import pytest
from benchmarks.n64.l1_decoder import score_decode as score


def test_split_profile_adds_one_write_per_token():
    # A split build shares its START header with a regular guarded TV story.
    header=b"LDEC,START,1,E3fix-ceea59df,m,c,c,8,128,1,1,1\n"
    assert score.expected_writes(header,128,story=True)==646
    assert score.expected_writes(header,128,story=True,split=True)==774


def test_split_timing_excludes_nested_cost():
    row=["C1","0"]+list(map(str,[1,2,3,4,5,60,10,6,7,8]))
    # 60 ticks for all stripes, including 50 on SP and 10 in prepare.
    assert score.split_profile(row,0,111,9,50,6)["stripes"]==60
    with pytest.raises(ValueError, match="non-overlap"):
        score.split_profile(row,0,110,9,50,6)
    with pytest.raises(ValueError, match="nested"):
        score.split_profile(row,0,111,9,51,6)
    with pytest.raises(ValueError, match="order"):
        score.split_profile(row,1,111,9,50,6)
    with pytest.raises(ValueError, match="order"):
        score.split_profile(row[:-1],0,111,9,50,6)
    for bad in ("0","-1","2.0","1_0","1"*12):
        with pytest.raises(ValueError, match="split timing"):
            score.split_profile(row[:-1]+[bad],0,111,9,50,6)


def test_guest_failure_before_media(tmp_path):
    writes = [b"LDEC,T,72,logits\n", b"LDEC,R,0,1,2,1,2\n", b"LDEC,DONE,1,0,72\n"]
    with pytest.raises(ValueError, match="DONE,1,0,72 LDEC,T,72,logits"):
        score._finished_screen(tmp_path, writes)
    with pytest.raises(ValueError, match="terminal mailbox"):
        score._finished_screen(tmp_path, writes[:-1])
    success = [b"LDEC,START"] * 4 + [b"LDEC,DONE,1,1,128\n"]
    with pytest.raises(ValueError, match="found 0"):
        score._finished_screen(tmp_path, success)
    one = tmp_path/"screenshot-1.png"
    one.touch()
    assert score._finished_screen(tmp_path, success) == one
    (tmp_path/"screenshot-2.png").touch()
    with pytest.raises(ValueError, match="found 2"):
        score._finished_screen(tmp_path, success)
    with pytest.raises(ValueError, match="DONE,1,0,72"):
        score._finished_screen(tmp_path, writes)


def receipt(tmp_path, monkeypatch, **extras):
    rom = tmp_path/"tiny.z64"
    data = tmp_path/"manifest.json"
    log = tmp_path/"guest.log"
    rom.write_bytes(b"example")
    doc = {"capsule":"ab"*32,"routes":[[[2,3]]*15],"valid_rows":[0],"c13":[0],"top":[12],"crc":[7],
           "arena":{"low":0xb0000,"high":0x73e1c0}}
    doc.update(extras)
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


def test_pages_include_segment_beginnings_and_skip_usb():
    from benchmarks.n64.l1_decoder.page_heads import page_heads
    period = 1 << 17
    a, b = bytes.fromhex("01236e7911223344"), bytes.fromhex("89ac9998abcf789e")
    doc = {"capsule":score.sha(a+b), "image":{"segments":[[period,period+8],[3*period,3*period+8]]}}
    heads = page_heads(a+b,doc)
    assert len(heads)==512 and heads[1:4]==[0x01236e79,0,0x89ac9998]
    with pytest.raises(ValueError):
        page_heads(b+a,doc)
    doc["image"]["segments"][1][0] -= 1
    with pytest.raises(ValueError):
        page_heads(a+b,doc)


def test_starts_bound_to_guest_and_position(tmp_path,monkeypatch):
    args=receipt(tmp_path,monkeypatch)
    log,rom,data=args
    doc=score.media_check(rom,data)
    doc.update(_wire=2,_starts=True)
    text=log.read_text().replace("c,8,1\n","c,8,1,1,0,1\n")
    text=text.replace("LDEC,T,", "LDEC,E,128,40,0,0,0,0,0,2,40,V1,33\nLDEC,T,")
    text=text.replace("LDEC,DONE,", "LDEC,E,0,104,0,0,0,0,0,2,104,V1,219\nLDEC,DONE,")
    log.write_text(text)
    assert [e['starts'] for e in score.check(*args,"fixture")['page_guard']]==[33,219]
    for old,new in [("V1,219","V1,218"),("V1,33","V1,34"),(",V1,219",""),
                    ("V1,219","V1,219,1"),("V1,33","V2,33")]:
        log.write_text(text.replace(old,new))
        with pytest.raises(ValueError):
            score.check(*args,"fixture")
    doc.pop("_starts")
    log.write_text(text)
    with pytest.raises(ValueError):
        score.check(*args,"fixture")


def test_page_rebuild_is_not_a_repair(tmp_path,monkeypatch):
    args=receipt(tmp_path,monkeypatch)
    log,rom,data=args
    doc=score.media_check(rom,data)
    doc["_wire"]=2
    text=log.read_text().replace("c,8,1\n","c,8,1,1,0,1\n")
    text=text.replace("LDEC,T,", "LDEC,E,128,40,0,0,0,0,0,2,40\nLDEC,T,")
    text=text.replace("LDEC,DONE,", "LDEC,E,0,104,0,0,0,0,0,2,104\nLDEC,DONE,")
    log.write_text(text)
    result=score.check(*args,"fixture")
    assert result["wire"]==2 and result["page_guard"][1]["restored"]==104
    assert not any(z["repairs"] for z in result["page_guard"])
    for bad in ["1,104","2,105","2,-1","0,0","2,104,0",""]:
        log.write_text(text.replace(",2,104\n",","+bad+"\n"))
        with pytest.raises(ValueError):
            score.check(*args,"fixture")
    log.write_text(text.replace(",2,104\n",",2,0\n").replace(",2,40\n",",2,0\n"))
    with pytest.raises(ValueError):
        score.check(*args,"fixture")
    doc["_wire"]=1
    log.write_text(text.replace(",2,104\n",",1,104\n").replace(",2,40\n",",1,0\n"))
    with pytest.raises(ValueError):
        score.check(*args,"fixture")


def test_page_correction_is_accounted(tmp_path,monkeypatch):
    args=receipt(tmp_path,monkeypatch)
    log,rom,data=args
    score.media_check(rom,data)["image"]={"segments":[[0,7]]}
    patched = log.read_text().replace("c,8,1\n","c,8,1,1,0,1\n")
    patched = patched.replace("LDEC,T,", "LDEC,E,128,40,0,0,0,0,0\nLDEC,T,")
    expected=rom.read_bytes()[:4].hex()
    repair=f"LDEC,E,0,104,1,10000000,231300,65787e77,{expected}\n"
    assert expected=="6578616d"
    patched=patched.replace("LDEC,DONE,",repair+"LDEC,DONE,")
    log.write_text(patched)
    assert score.check(*args,"fixture")["page_guard"][1]["repairs"]==1
    for before,after in ((repair,""),("E,0","E,1"),("104,1,","104,0,"),
                         ("104,1,","104,2,"),("10000000","10020000"),
                         ("231300","423ff8"),("65787e77","64787e77"),
                         (expected,"65784967"),("E,128","E,0")):
        assert before in patched
        log.write_text(patched.replace(before,after))
        with pytest.raises(ValueError):
            score.check(*args,"fixture")


@pytest.mark.parametrize("suffix,rows", [
    ("", 261), (",1", 261), (",1,0", 261), (",1,1", 389),
    (",1,0,1", 390), (",1,1,1", 518),
])
def test_exact_mailbox_count(suffix,rows):
    h=("LDEC,START,1,E3fix-ceea59df,m,c,0,0,128"+suffix+"\n").encode()
    assert score.expected_writes(h,128)==rows
    assert score.expected_writes(h,128,story=True)==rows+128


def test_story_feedback(tmp_path,monkeypatch):
    args=receipt(tmp_path,monkeypatch,prompt=[81],sampled=[10]*128)
    log=args[0]
    text=log.read_text().replace("LDEC,DONE","LDEC,S,0,81,10\nLDEC,DONE")
    log.write_text(text)
    d=score.check(*args,"fixture")
    assert d["generated"]==1 and d["prompt_length"]==1 and "on-device" in d["scope"]
    for change in ("","LDEC,S,0,81,1\n","LDEC,S,0,8,10\n","LDEC,S,1,81,10\n",
                   "LDEC,S,0,81,10\n"*2):
        log.write_text(text.replace("LDEC,S,0,81,10\n",change))
        with pytest.raises(ValueError):
            score.check(*args,"fixture")


def test_abba_page_study():
    h=b"LDEC,START,1,E3fix-ceea59df,m,c,0,0,1,1,1,1,1\n"
    assert score.expected_writes(h,1)==26
    rows = []
    for k in range(16):
        arm=k//4
        site=(arm+k)&3
        page=("12cc0000","13c20000")[site//2]
        addr=("231300","425b00","231d00","426500")[site]
        rows.append(f"S,{k},{page},{addr},{int(arm in (1,2))},0,0,0,0,0,33,34,40,f0305,f0305,40,0".split(","))
    assert len(score.check_study(rows,b""))==16
    rows[0][5:10]=["1","1","1","32","ab"]
    assert score.check_study(rows,b"")[0]["got"]==0xab
    rows[0][8]="33"
    with pytest.raises(ValueError,match="page witness"):
        score.check_study(rows,b"")
    with pytest.raises(ValueError,match="page block count"):
        score.check_study(rows[:15],b"")


def test_loaded_page_study():
    h=b"LDEC,START,1,E3fix-ceea59df,m,c,0,0,1,1,1,1,1,1\n"
    assert score.expected_writes(h,1)==58
    rows=[]
    for k in range(48):
        arm=k//6
        site=(arm+k)%6
        page=("12cc0000","13c20000","11c60000")[site//2]
        addr=("231300","425b00","231d00","426500","231b00","426300")[site]
        load=("1,6500,6506" if arm in (1,2,5,6) else "0,0,0")
        split=int(arm in (1,3,4,6))
        rows.append(f"S,{k},{page},{addr},{split},0,0,0,0,0,3300000,7000000,40,f0305,f0305,40,0,{load}".split(","))
    result=score.check_study(rows,b"",True)
    from collections import Counter
    counts=Counter((r["page"],r["dst"],r["active"],r["split"]) for r in result)
    assert len(counts)==24 and set(counts.values())=={2}
    for i,index,wrong in [(0,17,"1"), (6,18,"0"), (6,19,"6500"), (0,4,"1"),(3,13,"f0405")]:
        old=rows[i][index]
        rows[i][index]=wrong
        with pytest.raises(ValueError):
            score.check_study(rows,b"",True)
        rows[i][index]=old
