"""Tests for media-bound, paired bank and start/cross PI trials."""
import pytest
from benchmarks.n64.l1_decoder import score_decode as decoder

SEGMENTS=[[0x140000,58708480],[0x3900000,66940360]]
class Media:
    def __getitem__(self, s):
        assert s.stop-s.start==4
        return bytes.fromhex("8897ab88") if s.start==0x3c0000 else bytes.fromhex("88978897")

def clean(wire=2):
    return [f"Y,{k},{wire},{32*(493-2*((k+(k>>3))>>1&1))},12000,8000,0,0,0,0,0,0,0,3071240,f0305,f0305,3071240,0".split(",") for k in range(64)]

def test_sweep_complete():
    doc=decoder.check_sweep(clean(),Media(),2,SEGMENTS)
    for b in (0,1):
        for i in (0,4096):
            for c in (0,1):
                g=[row for row in doc if (row['bank'],row['interior'],row['cross'])==(b,i,c)]
                assert len(g)==8 and sum(row['windows'] for row in g)==256*(493-2*c)
    h=b"LDEC,START,1,E3fix-ceea59df,m,c,0,0,1,1,1,1,1,1,1,1"
    assert decoder.expected_writes(h,1,story=True)==75

def test_sweep_observed():
    rows=clean(1)
    rows[2][6:13]=["1","1","1","0","2007","103c0000","88978b8f"]
    assert decoder.check_sweep(rows,Media(),1,SEGMENTS)[2]["want"]==0x8897ab88
    for i,x in [(3,"15776"),(5,"0"),(6,"0"),(7,"0"),(8,"0"),(10,"2000"),
                (11,"10140000"),(11,"103c1000"),(11,"13800000"),(11,"103c0004"),
                (12,"8897ab88"),(14,"f0405"),(17,"1")]:
        bad=[r.copy() for r in rows]
        bad[2][i]=x
        with pytest.raises(ValueError):
            decoder.check_sweep(bad,Media(),1,SEGMENTS)

def test_sweep_mirror_reports_new_fault_classes():
    rows=clean()
    rows[0][6:13]=["1","1","1","1","1","10140000","88978896"]
    assert decoder.check_sweep(rows,Media(),2,SEGMENTS)[0]["alien"]==1
    rows[0][9]="0"
    with pytest.raises(ValueError):
        decoder.check_sweep(rows,Media(),2,SEGMENTS)
    rows[0][6:13]=["1","1","0","0","0","10140004","10028894"]
    assert decoder.check_sweep(rows,Media(),2,SEGMENTS)[0]["words"]==1
    with pytest.raises(ValueError):
        decoder.check_sweep(rows[:-1],Media(),2,SEGMENTS)
