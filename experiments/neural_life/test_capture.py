"""Offline USB framebuffer verifier fixtures (no N64 console access)."""
import unittest
import numpy as np
import parse_framebuffer
from parse_series import parse_series


def fixture(width=80, stride=4, height=60):
    words=np.empty((height,width),dtype=np.uint16)
    for y in range(height):
        for x in range(width):
            words[y,x]=(((x*3+y)%32)<<11)|(((y*7+x)%32)<<6)|(((x+y*5)%32)<<1)|1
    h=f"LIFE,PIX_BEGIN,width={width},height={height},stride={stride},format=RGBA16,frame=179\n"
    sig=0
    for y in range(height):
        for half in range(2):
            row=words[y,half*(width//2):(half+1)*(width//2)]
            for x,value in enumerate(row):
                sig^=int(value)+((half*(width//2)+x)*257+y*13)
            h+=f"LIFE,PIX,row={y},half={half},data="+"".join(f"{int(v):04x}" for v in row)+"\n"
    h+=f"LIFE,PIX_END,frame=179,xor={sig&0xffffffff:08x}\n"
    return h


def fixture_series():
    original=fixture()
    lines=[]
    for slot,frame in enumerate((240,1440,2880,4560)):
        steps=frame//6+1
        mode=1
        lines.append(f"LIFE,SNAPSHOT,slot={slot},frame={frame},steps={steps},mode={mode}")
    lines.append("LIFE,SERIES_BEGIN,count=4,format=RGBA16,stride=4")
    for slot,frame in enumerate((240,1440,2880,4560)):
        steps=frame//6+1
        segment=original.replace("frame=179",f"frame={frame}")
        segment=segment.replace(f"frame={frame}\n",f"frame={frame},slot={slot},steps={steps},mode=1\n",1)
        segment=segment.replace(f"xor=", "xor=", 1)
        end=f"LIFE,PIX_END,frame={frame},xor="
        ix=segment.index(end)
        segment=segment[:ix]+segment[ix:].rstrip()+f",slot={slot}\n"
        lines.append(segment.rstrip())
    lines.append("LIFE,SERIES_END,count=4")
    lines.append("LIFE,PIX_CAPTURE_DONE,holding_for_host_reboot")
    return "\n".join(lines)+"\n"


class CaptureTests(unittest.TestCase):
    def test_four_buffered_frames(self):
        images,metadata=parse_series(fixture_series())
        self.assertEqual(len(images),4)
        self.assertEqual([m["guest_frame"] for m in metadata],[240,1440,2880,4560])
        self.assertEqual(images[0].shape,(240,320,3))

    def test_reject_corrupted_series(self):
        source=fixture_series()
        with self.assertRaises(ValueError):
            parse_series(source.replace("LIFE,SERIES_END,count=4", "LIFE,SERIES_END,count=3"))
        with self.assertRaises(ValueError):
            parse_series(source.replace("slot=2,steps=481", "slot=2,steps=482",1))

    def test_complete_frame_and_checksum(self):
        rgb,info=parse_framebuffer.parse(fixture())
        self.assertEqual(rgb.shape,(240,320,3))
        self.assertGreater(info["unique_colors"],24)
        self.assertEqual(info["frame"],179)

    def test_complete_480i_frame(self):
        rgb,info=parse_framebuffer.parse(fixture(128,4,120))
        self.assertEqual(rgb.shape,(480,512,3))
        self.assertEqual(info["sample_spacing_px"],4)

    def test_reject_missing_half_row(self):
        lines=fixture().splitlines()
        missing=[ln for ln in lines if "row=14,half=1" not in ln]
        with self.assertRaises(ValueError):
            parse_framebuffer.parse("\n".join(missing))

    def test_reject_corrupted_checksum(self):
        s=fixture()
        idx=s.index("PIX_END")
        s=s[:idx]+s[idx:].replace("xor=","xor=dead",1)
        with self.assertRaises(ValueError):
            parse_framebuffer.parse(s)

    def test_reject_duplicate_half_row(self):
        s=fixture()
        row=[ln for ln in s.splitlines() if "row=4,half=1" in ln][0]
        with self.assertRaises(ValueError):
            parse_framebuffer.parse(s.replace(row,row+"\n"+row))

if __name__=="__main__":
    unittest.main()
