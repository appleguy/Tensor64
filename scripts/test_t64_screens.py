import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

from t64_screens import ScreenPackets, collect_screens, write_screens


def synthetic_png():
    def chunk(kind, data):
        payload = kind + data
        return struct.pack('>I', len(data)) + payload + struct.pack('>I', zlib.crc32(payload))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(b'\0\xff\0\0\xff')) + chunk(b'IEND', b''))


class ScreenCaptureTest(unittest.TestCase):
    def test_raw_rgba16_packets_are_written_as_png(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            screens = ScreenPackets(run)
            screens.packet(3, struct.pack('>IIII', 4, 2, 2, 1))
            screens.packet(4, bytes.fromhex('f80107c1'))  # red, green, opaque
            screens.packet(1, b'T64STATUS,SCREEN,phase=DE')
            screens.packet(1, b'CODE,ticks=77,ticks_per_sec=46875000\n')
            self.assertEqual(screens.screens[0]['path'], 'screen-decode-1.png')
            png = (run / screens.screens[0]['path']).read_bytes()
            self.assertTrue(png.startswith(b'\x89PNG\r\n\x1a\n'))
            offset = 8
            compressed = b''
            while offset < len(png):
                length = struct.unpack('>I', png[offset:offset+4])[0]
                tag = png[offset+4:offset+8]
                payload = png[offset+8:offset+8+length]
                self.assertEqual(struct.unpack('>I', png[offset+8+length:offset+12+length])[0],
                                 zlib.crc32(tag + payload))
                if tag == b'IDAT': compressed += payload
                offset += 12 + length
            self.assertEqual(zlib.decompress(compressed), bytes.fromhex('00f80000ff00f800ff'))
            self.assertEqual(screens.screens[0]['usb_ticks'], 77)
            with self.assertRaises(ValueError):
                screens.packet(4, b'bad')

    def test_collects_reported_pngs_and_preserves_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            image = synthetic_png()
            for name in ('screenshot-123.1.png', 'screenshot-123.2.png', 'screenshot-123.3.png'):
                (run / name).write_bytes(image)
            log = ('Wrote 160x120 pixels to [screenshot-123.1.png]\n'
                   'T64STATUS,SCREEN,phase=BOOT,ticks=42,ticks_per_sec=46875000\n'
                   'Wrote 160x120 pixels to [screenshot-123.2.png]\n'
                   'Wrote 160x120 pixels to [screenshot-123.3.png]\n'
                   'T64STATUS,SCREEN,phase=DONE,ticks=50,ticks_per_sec=46875000\n')
            screens = collect_screens(run, log)
            self.assertEqual([s['path'] for s in screens], ['screen-boot-1.png', 'screen-unknown-1.png', 'screen-done-1.png'])
            self.assertEqual(screens[0]['usb_ticks'], 42)
            self.assertIsNone(screens[1]['usb_ticks'])
            for s in screens:
                self.assertEqual((run / s['path']).read_bytes(), image)
            (run / 'run.json').write_text('{"status":"ok"}')
            write_screens(run, screens)
            receipt = json.loads((run / 'run.json').read_text())
            self.assertEqual(receipt['status'], 'ok')
            self.assertEqual(receipt['screenshots'], screens)
            done = run / 'screen-done-1.png'
            os.utime(done, ns=(2000000000000000000, 2000000000000000000))
            script = Path(__file__).with_name('t64_screen_last.py')
            result = subprocess.run([sys.executable, str(script), str(run)], capture_output=True, text=True, check=True)
            self.assertEqual(Path(result.stdout.strip()), done.resolve())

    def test_unreported_files_and_missing_output_are_not_claimed(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            stray = run / 'screenshot-123.4.png'
            stray.write_bytes(synthetic_png())
            self.assertEqual(collect_screens(run, 'Wrote 160x120 pixels to [screenshot-99.9.png]\n'), [])
            self.assertTrue(stray.exists())


if __name__ == '__main__':
    unittest.main()
