"""HOST policy checks for the full SC64 readback and the 5/3/15/0 guest."""
import hashlib
import struct
import zlib

import pytest

from scripts import run_l1_panel_physical as panel


def chunk(tag, value):
    return struct.pack('<4I', tag, 8+len(value), zlib.crc32(value), len(value)) + value


def package(image, info=b''):
    header = b'SC64 Update v2.0'
    return (header + (chunk(1, info) if info else b'') + chunk(2, b'a'*8)
            + chunk(3, image) + chunk(4, b'z'*8))


def test_update_and_readback_are_distinct(monkeypatch):
    image = b'\x55'*0x19160
    update = package(image, b'unitcase')
    monkeypatch.setattr(panel, 'ROLLBACK', hashlib.sha256(update).hexdigest())
    monkeypatch.setattr(panel, 'FPGA', hashlib.sha256(image).hexdigest())
    expected = panel.expected_backup(update)
    full = image.ljust(0x2bfc0, b'\0')
    assert panel.parts(package(full)) == expected
    assert panel.parts(package(image)) != expected
    for which in (5, len(image)-1, len(image)+1, len(full)-1):
        altered = bytearray(full)
        altered[which] ^= 1
        assert panel.parts(package(altered)) != expected


def test_reject_incomplete_corrupt_duplicate():
    original = package(b'm'*8)
    for damaged in (b'', original[:-1], original[:-1]+b'X', original+chunk(3,b'd'*8)):
        with pytest.raises((ValueError, struct.error)):
            panel.parts(damaged)


def test_guest_identity_and_active_phase(tmp_path):
    """Synthetic parse fixture. The console runner supplies the cart readback separately."""
    from benchmarks.n64.aggressive_core_probe.score_ares import score

    rom = tmp_path / "test.z64"
    rom.write_bytes(b"fixture")
    log = tmp_path / "guest.log"
    lines = ["T64RUNNER,SESSION,id=fixture", "ROM_SHA256="+panel.sha(rom),
             "CEIL,START,v=2,gateware_required=E3fix-ceea59df,d=512,loops=8,head=128,"
             "tokens=4,trials=3,body_bytes=524288,boot_ok=1,count_hz_nominal=46875000"]
    for mode in range(4):
        for k in range(8):
            lines.append(f"CEIL,SWEEP,mode={mode},k={k},launch=1,first=2,last=8,halt=9")
        for trial in range(3):
            for i in range(4):
                key = f"mode={mode},trial={trial},id={i}"
                traffic = mode in (1, 2)
                if traffic:
                    lines.append(f"CEIL,WINDOW,{key},audit=0,boot=aa,phase=000f0305,restore=aa")
                lines.append(f"CEIL,TOKEN,{key},count=10,active=9,stripe_window=6,cpu=3,tail=1,"
                             f"head=1,pi_bytes={65536 if traffic else 0},pi_start=0,"
                             f"pi_done_ub={4 if traffic else 0},state={i},logits=b,top=5,asset=c,ok=1")
    for i in range(4):
        lines.append(f"CEIL,WINDOW,mode=1,trial=0,id={i},audit=1,boot=aa,phase=000f0305,restore=aa")
        lines.append(f"CEIL,AUDIT,id={i},sweeps=8,bad=00,state={i},logits=b,top=5,ok=1")
    lines.append("CEIL,DONE,ok=1,sp_status=00000043,progress=2")
    raw = "\n".join(lines)+"\n"
    log.write_text(raw)
    result = score(log, rom, console_session="fixture")
    assert result["ares_sha256"] is None
    assert result["pi_windows"] == 28
    assert result["byte_compared_int16_lanes"] == 16896
    with pytest.raises(AssertionError):
        score(log, rom)
    for changed in (raw+"ARES_SHA256="+"a"*64+"\n", raw+"ERROR,FAIL\n",
                    raw.replace("phase=000f0305", "phase=000f0405", 1),
                    raw.replace("restore=aa", "restore=ab", 1),
                    raw.replace("bad=00", "bad=01", 1),
                    raw.replace("id=fixture", "id=other", 1),
                    raw.replace("logits=b", "logits=d", 1)):
        log.write_text(changed)
        with pytest.raises(AssertionError):
            score(log, rom, console_session="fixture")
