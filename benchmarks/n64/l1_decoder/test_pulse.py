"""Protocol tests for controlled high-halfword changes."""
import pytest
from benchmarks.n64.l1_decoder import pulse, score_decode as score


def fixture(arm):
    media=pulse.compose(bytes.fromhex("80371240")+bytes(4092),arm)
    head=f"{pulse.ARMS[arm]:04x}5555"
    rows=[f"X,{k},{head},100,77,0,0,0,0,0,0,0,0,0,3071240,f0305,f0305,3071240,0".split(",") for k in range(64)]
    return media,rows


@pytest.mark.parametrize("arm",list(pulse.ARMS))
def test_pulse_media(arm):
    media,rows=fixture(arm)
    doc=score.check_pulse(rows,media)
    assert len(doc)==64
    assert {sum(v["windows"] for v in doc if (v["edge"],v["split"],v["bank"])==(e,s,b))
            for e in (False,True) for s in (0,1) for b in (0,1)}=={32768}
    h=b"LDEC,START,1,E3fix-ceea59df,m,c,0,0,1,1,1,1,1,1,1"
    assert score.expected_writes(h,1)==74
    changed=bytearray(media)
    changed[pulse.OTHER+2]^=1
    with pytest.raises(ValueError):score.check_pulse(rows,changed)
    with pytest.raises(ValueError):score.check_pulse(rows[:-1],media)


def test_pulse_does_not_hide_mismatch():
    media,rows=fixture("quiet")
    rows[1][5:14]=["1","32","55555557","1","1","1","2","0","1"]
    assert score.check_pulse(rows,media)[1]["mixed_outside"]==1
    for index,bad in [(5,"0"),(6,"33"),(7,"55555555"),(8,"0"),(10,"0"),
                      (11,"0"),(12,"9"),(15,"f0405")]:
        faulty=[r.copy() for r in rows]
        faulty[1][index]=bad
        with pytest.raises(ValueError):score.check_pulse(faulty,media)
