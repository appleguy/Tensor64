"""Collect PNGs emitted by sc64deployer debug from an isolated run directory."""
from pathlib import Path
import json
import re

# debug.rs writes the PNG before the guest's T64STATUS,SCREEN line arrives.
EVENT = re.compile(
    r'Wrote \d+x\d+ pixels to \[(screenshot-[0-9.]+\.png)\]'
    r'|T64STATUS,SCREEN,phase=([A-Za-z0-9_-]+),ticks=(\d+),ticks_per_sec=(\d+)'
)


def collect_screens(run_dir: Path, log: str) -> list[dict]:
    """Rename reported screenshots and return their phase and measured USB ticks.

    Missing phase messages remain unknown; absent files are not invented.
    Unreported files are untouched. Call once, after the debug process stops.
    """
    run_dir = Path(run_dir).resolve()
    pending = None
    found = []

    def finish(phase='unknown', ticks=None, rate=None):
        nonlocal pending
        if pending is None:
            return
        source = run_dir / pending
        pending = None
        if not source.is_file():
            return
        number = 1
        while (run_dir / f'screen-{phase}-{number}.png').exists():
            number += 1
        target = run_dir / f'screen-{phase}-{number}.png'
        source.rename(target)
        found.append({'path': target.name, 'phase': phase,
                      'usb_ticks': ticks, 'ticks_per_second': rate})

    for match in EVENT.finditer(log):
        if match.group(1):
            finish()
            pending = match.group(1)
        elif pending:
            finish(match.group(2).lower(), int(match.group(3)), int(match.group(4)))
    finish()
    return found


def write_screens(run_dir: Path, screens: list[dict]) -> None:
    """Merge screenshot metadata into the run receipt without losing other fields."""
    path = Path(run_dir) / 'run.json'
    receipt = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(receipt, dict):
        raise ValueError('run.json must contain an object')
    receipt.setdefault('screenshots', []).extend(screens)
    path.write_text(json.dumps(receipt, indent=2) + '\n')


def rgba16_png(width: int, height: int, data: bytes) -> bytes:
    """Encode a big-endian N64 RGBA5551 framebuffer as an RGBA PNG.

    Expansion matches the SC64 deployer's debug screenshot implementation.
    """
    import struct
    import zlib
    if not (0 < width <= 4096 and 0 < height <= 4096 and width * height <= 4_194_304):
        raise ValueError('invalid screenshot dimensions')
    if len(data) != width * height * 2:
        raise ValueError('screenshot byte count does not match dimensions')
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # PNG filter: none
        for x in range(width):
            p = 2 * (y * width + x)
            hi, lo = data[p], data[p + 1]
            rows.extend(((hi >> 3) << 3, (((hi & 7) << 2) | (lo >> 6)) << 3,
                         ((lo >> 1) & 31) << 3, (lo & 1) * 255))

    def chunk(tag, payload):
        body = tag + payload
        return struct.pack('>I', len(payload)) + body + struct.pack('>I', zlib.crc32(body))
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')


class ScreenPackets:
    """Collect SC64 debug screenshot packets and the following phase log."""
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.header = None
        self.pending = None
        self.text = b''
        self.screens = []

    def packet(self, datatype: int, data: bytes):
        import struct
        if datatype == 3:
            self.header = data
        elif datatype == 4:
            self.finish()
            header, self.header = self.header, None
            if header is None or len(header) != 16:
                raise ValueError('screenshot without 16-byte metadata')
            kind, pixel_bytes, width, height = struct.unpack('>IIII', header)
            if kind != 4 or pixel_bytes != 2:
                raise ValueError('unsupported screenshot format')
            image = rgba16_png(width, height, data)
            self.pending = image
        elif datatype == 1:
            self.text += data
            while b'\n' in self.text:
                line, self.text = self.text.split(b'\n', 1)
                match = re.search(rb'T64STATUS,SCREEN,phase=([A-Za-z0-9_-]+),ticks=(\d+),ticks_per_sec=(\d+)', line)
                if match and self.pending is not None:
                    self.finish(match.group(1).decode('ascii').lower(), int(match.group(2)), int(match.group(3)))
            # Bound incomplete text without truncating a useful trailing line.
            self.text = self.text[-4096:]

    def finish(self, phase='unknown', ticks=None, rate=None):
        if self.pending is None:
            return
        number = 1
        while (self.run_dir / f'screen-{phase}-{number}.png').exists():
            number += 1
        name = f'screen-{phase}-{number}.png'
        (self.run_dir / name).write_bytes(self.pending)
        self.pending = None
        self.screens.append({'path': name, 'phase': phase, 'usb_ticks': ticks,
                             'ticks_per_second': rate})
