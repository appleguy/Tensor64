import pytest

from audit_ares_cache_control import audit


# Functional fields from the archived log, not timing fields.
CAPTURE = """T64TLUT,FILL,out0=f801,before=5a5a,attached=f801
T64TLUT,RUN,mode=copy,fmt=ci8,texels=16384,mismatch=0,xor=0x0000,out0=982fb8b4,crc=df1f35b4,want_crc=df1f35b4
T64TLUT,RUN,mode=copy,fmt=ci4,texels=16384,mismatch=0,xor=0x0000,out0=92a0308a,crc=a58c24f9,want_crc=a58c24f9
T64TLUT,RUN,mode=1cycle,fmt=ci8,texels=16384,mismatch=8636,xor=0x0001,out0=982fb8b5,crc=b3b6d73d,want_crc=df1f35b4
T64TLUT,RUN,mode=1cycle,fmt=ci4,texels=16384,mismatch=6141,xor=0x0001,out0=92a1308b,crc=cb87c283,want_crc=a58c24f9
T64TLUT,RUN,mode=comb_tex_x_prim,fmt=ci8,texels=16384,mismatch=0,xor=0x0000,out0=4817585b,crc=28d83b3c,want_crc=28d83b3c
T64TLUT,END,errors=0,pass=1
"""


def test_classification():
    result = audit(CAPTURE)
    assert result["arbitrary_16_bit_palette_exact_modes"] == ["copy/ci8", "copy/ci4"]
    assert [r["mismatches"] for r in result["rows"]] == [0, 0, 8636, 6141, 0]
    assert result["hardware_release"] is False


@pytest.mark.parametrize("old,new", [
    ("attached=f801", "attached=0000"),
    ("crc=cb87c283", "crc=00000000"),
    ("mismatch=8636", "mismatch=0"),
    ("T64TLUT,RUN,mode=comb_", "omitted,mode=comb_"),
    ("T64TLUT,END", "omitted,END"),
])
def test_reject_invalid_capture(old, new):
    with pytest.raises(ValueError):
        audit(CAPTURE.replace(old, new))
