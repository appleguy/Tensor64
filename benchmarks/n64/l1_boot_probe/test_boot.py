"""Guest verification regressions use constructed PNGs, no live device."""
from struct import pack
from zlib import crc32, compress
import pytest

from benchmarks.n64.l1_boot_probe import generate, score_boot


def chunk(key, body):
    return pack(">I",len(body)) + key + body + pack(">I",crc32(key+body))


def picture():
    # Reconstruct uniform white over all five PNG predictors, 160x32 RGBA.
    white = bytes([248,248,248,255])
    data = bytearray()
    for y in range(32):
        k = y%5
        data.append(k)
        if k == 0:
            data.extend(white*160)
        elif k == 1:
            data.extend(white+bytes(636))
        elif k == 3:
            data.extend(bytes([124,124,124,128])+bytes(636))
        else:
            data.extend(bytes(640))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",pack(">IIBBBBB",160,32,8,6,0,0,0))
            + chunk(b"IDAT",compress(data)) + chunk(b"IEND",b""))


def test_story_screen_requires_full_surface(tmp_path):
    from struct import pack
    from zlib import compress, crc32

    def part(tag, body):
        return pack(">I",len(body)) + tag + body + pack(">I",crc32(tag+body))

    png = tmp_path / "screenshot-story.png"
    def write(rows):
        png.write_bytes(b"\x89PNG\r\n\x1a\n"
                        + part(b"IHDR",pack(">IIBBBBB",320,240,8,6,0,0,0))
                        + part(b"IDAT",compress((b"\0"+bytes([248,0,0,255])*320)*rows))
                        + part(b"IEND",b""))
    write(240)
    assert score_boot._read_screen(png,story=True)==b"\xf8\x01"*(320*240)
    with pytest.raises(ValueError):
        score_boot._read_screen(png)
    for n in [239,241]:
        write(n)
        with pytest.raises(ValueError):
            score_boot._read_screen(png,story=True)


def test_screen_and_logger(tmp_path):
    png = tmp_path / "screenshot-probe.png"
    data = picture()
    png.write_bytes(data)
    assert score_boot._read_screen(png) == b"\xff"*10240
    log = tmp_path / "panel-guest-20261212.log"
    first = b"T64STATUS,SCREEN,phase=BOOT,width=160,height=32,ticks=111\n"
    last = b"LBOOT,DONE,1,1,8\n"
    log.write_bytes(first + b"LBOOT,row\n"*10 + last)
    packet = score_boot.reconstruct_mailbox(tmp_path)
    assert packet == last + first[len(last):] + b"\xff"*(10240-len(first))
    log.write_bytes(first + last)
    with pytest.raises(ValueError):
        score_boot.reconstruct_mailbox(tmp_path)
    png.write_bytes(data[:70]+bytes([data[70]^1])+data[71:])
    with pytest.raises(ValueError):
        score_boot._read_screen(png)


def test_coverage():
    generate.verify_partition([(8,8),(0,8)],16)
    for xs in ([(0,8),(0,8)],[(0,8),(9,7)],[(0,8)],[(0,8),(8,0),(8,8)]):
        with pytest.raises(ValueError):
            generate.verify_partition(xs,16)
