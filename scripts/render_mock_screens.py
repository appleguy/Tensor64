#!/usr/bin/env python3
"""Render mock status screens and ASCII test sheets using SF Mono font atlases."""
import os, struct, zlib
from pathlib import Path

COLOR_BG = 0x0001
COLOR_TEXT_WHITE = 0xffff
COLOR_TEXT_MUTED = 0xce79
COLOR_TEXT_DIM = 0x94b3
COLOR_TRACK_BG = 0x2109
ACCENT_PASS = 0x07e1
ACCENT_RUN = 0xfd20
ACCENT_FAIL = 0xf801

def write_png(filename, width, height, raw_pixels):
    rgba = bytearray(width * height * 4)
    for i in range(width * height):
        val = raw_pixels[i]
        r = ((val >> 11) & 0x1f) * 255 // 31
        g = ((val >> 6) & 0x1f) * 255 // 31
        b = ((val >> 1) & 0x1f) * 255 // 31
        a = 255 if (val & 1) else 0
        idx = i * 4
        rgba[idx] = r
        rgba[idx+1] = g
        rgba[idx+2] = b
        rgba[idx+3] = a
    raw_rows = b''.join(b'\x00' + rgba[y*width*4 : (y+1)*width*4] for y in range(height))
    compressed = zlib.compress(raw_rows, 9)
    def chunk(ctype, data):
        return struct.pack('>I', len(data)) + ctype + data + struct.pack('>I', zlib.crc32(ctype + data) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', compressed) + chunk(b'IEND', b'')
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with open(filename, 'wb') as fp:
        fp.write(png)

class FontAtlas:
    def __init__(self, path):
        data = Path(path).read_bytes()
        hdr = struct.unpack("4sBBBBBBBB", data[:12])
        self.magic = hdr[0]
        self.version = hdr[1]
        self.first_char = hdr[2]
        self.num_chars = hdr[3]
        self.cell_w = hdr[4]
        self.cell_h = hdr[5]
        self.bytes_per_row = hdr[6]
        self.bpp = hdr[7]
        self.glyph_bytes = data[12:]

class Renderer:
    def __init__(self, w, h, font_reg, font_bold):
        self.w = w
        self.h = h
        self.pixels = [COLOR_BG] * (w * h)
        self.font_reg = font_reg
        self.font_bold = font_bold

    def blend(self, bg, fg, alpha15):
        if alpha15 == 0: return bg
        if alpha15 >= 15: return fg
        inv = 15 - alpha15
        r = (((fg >> 11) & 0x1f) * alpha15 + ((bg >> 11) & 0x1f) * inv + 7) // 15
        g = (((fg >> 6) & 0x1f) * alpha15 + ((bg >> 6) & 0x1f) * inv + 7) // 15
        b = (((fg >> 1) & 0x1f) * alpha15 + ((bg >> 1) & 0x1f) * inv + 7) // 15
        return (r << 11) | (g << 6) | (b << 1) | 1

    def draw_glyph(self, x, y, char, color, font):
        c = ord(char)
        if c < font.first_char or c >= font.first_char + font.num_chars:
            c = ord(' ')
        idx = c - font.first_char
        glyph_offset = idx * font.cell_h * font.bytes_per_row
        for r in range(font.cell_h):
            py = y + r
            if py < 0 or py >= self.h: continue
            row_offset = glyph_offset + r * font.bytes_per_row
            for col in range(font.cell_w):
                px = x + col
                if px < 0 or px >= self.w: continue
                b = self.font_reg.glyph_bytes[row_offset + col // 2] if font == self.font_reg else self.font_bold.glyph_bytes[row_offset + col // 2]
                a = (b >> 4) if (col % 2 == 0) else (b & 0x0f)
                if a > 0:
                    self.pixels[py * self.w + px] = self.blend(self.pixels[py * self.w + px], color, a)

    def draw_text(self, x, y, text, color, bold=False):
        font = self.font_bold if bold else self.font_reg
        max_right = 294
        cw = font.cell_w
        cols_avail = (max_right - x) // cw
        if cols_avail <= 0: return
        if len(text) > cols_avail:
            print_chars = cols_avail - 1 if cols_avail > 1 else cols_avail
            for i in range(print_chars):
                self.draw_glyph(x, y, text[i], color, font)
                x += cw
            if cols_avail > 1:
                self.draw_glyph(x, y, '.', color, font)
            return
        for ch in text:
            if x + cw > max_right: break
            self.draw_glyph(x, y, ch, color, font)
            x += cw

    def draw_rect(self, x, y, w, h, color):
        for r in range(h):
            py = y + r
            if py < 0 or py >= self.h: continue
            for c in range(w):
                px = x + c
                if px < 0 or px >= self.w: continue
                self.pixels[py * self.w + px] = color

    def draw_bar(self, x, y, w, h, cur, total, fg_col, bg_col):
        self.draw_rect(x, y, w, h, bg_col)
        if total > 0 and cur > 0:
            fill_w = min(w, (w * cur) // total)
            if fill_w > 0:
                self.draw_rect(x, y, fill_w, h, fg_col)

    def draw_beat(self, is_park, phase_pass=True):
        bsz = 8 if is_park else 6
        bx = 294 - bsz
        by = 20 if is_park else 5
        col = ACCENT_PASS if phase_pass else COLOR_TRACK_BG
        for y in range(bsz):
            for x in range(bsz):
                self.pixels[(by + y) * self.w + bx + x] = col if (y == 0 or y == bsz - 1 or x == 0 or x == bsz - 1 or True) else COLOR_BG

def render_ascii_test_sheet(font_path, out_png, cell_w, cell_h):
    f = FontAtlas(font_path)
    cols = 16
    rows = 6
    pad = 4
    w = cols * (cell_w + pad) + pad
    h = rows * (cell_h + pad) + pad
    rend = Renderer(w, h, f, f)
    for i in range(96):
        ch = chr(32 + i)
        c = i % cols
        r = i // cols
        x = pad + c * (cell_w + pad)
        y = pad + r * (cell_h + pad)
        rend.draw_glyph(x, y, ch, COLOR_TEXT_WHITE, f)
    write_png(out_png, w, h, rend.pixels)

def main():
    fonts_dir = Path("/Volumes/NVM/Tensor64-Private/working/fonts/sf-mono")
    out_dir = Path("/Volumes/NVM/Tensor64-Private/working/status_screens")
    
    reg_8x16 = FontAtlas(fonts_dir / "sf_mono_regular_8x16.bin")
    bold_8x16 = FontAtlas(fonts_dir / "sf_mono_semibold_8x16.bin")
    reg_7x14 = FontAtlas(fonts_dir / "sf_mono_regular_7x14.bin")
    bold_7x14 = FontAtlas(fonts_dir / "sf_mono_semibold_7x14.bin")
    
    render_ascii_test_sheet(fonts_dir / "sf_mono_regular_8x16.bin", out_dir / "ascii_test_sheet_8x16.png", 8, 16)
    render_ascii_test_sheet(fonts_dir / "sf_mono_regular_7x14.bin", out_dir / "ascii_test_sheet_7x14.png", 7, 14)
    
    # Mock Park Idle 320x240
    r = Renderer(320, 240, reg_8x16, bold_8x16)
    r.draw_text(26, 20, "park          0dd6047f", COLOR_TEXT_WHITE, bold=True)
    r.draw_text(26, 38, "Deploy: 2026-11-11 14:20:00", COLOR_TEXT_MUTED, bold=False)
    r.draw_rect(26, 56, 268, 1, COLOR_TRACK_BG)
    
    r.draw_text(26, 64, "STATUS", COLOR_TEXT_DIM, bold=True)
    r.draw_text(98, 64, "IDLE (Standby)", ACCENT_PASS, bold=True)
    r.draw_text(26, 82, "Uptime", COLOR_TEXT_DIM, bold=False)
    r.draw_text(98, 82, "00:04:12 (252 s)", COLOR_TEXT_MUTED, bold=False)
    r.draw_rect(26, 102, 268, 1, COLOR_TRACK_BG)
    
    r.draw_text(26, 110, "LAST RUN", COLOR_TEXT_DIM, bold=True)
    r.draw_text(98, 110, "synthetic_token", COLOR_TEXT_WHITE, bold=True)
    r.draw_text(26, 128, "Result", COLOR_TEXT_DIM, bold=False)
    r.draw_text(98, 128, "PASS", ACCENT_PASS, bold=True)
    r.draw_text(160, 128, "SHA8:", COLOR_TEXT_DIM, bold=False)
    r.draw_text(205, 128, "1361269d", COLOR_TEXT_WHITE, bold=False)
    r.draw_text(26, 146, "Ended", COLOR_TEXT_DIM, bold=False)
    r.draw_text(98, 146, "2026-11-11 14:18:42", COLOR_TEXT_MUTED, bold=False)
    r.draw_text(26, 164, "Perf", COLOR_TEXT_DIM, bold=False)
    r.draw_text(98, 164, "42.1 ms/tok (23.8 tok/s)", COLOR_TEXT_MUTED, bold=False)
    r.draw_rect(26, 184, 268, 1, COLOR_TRACK_BG)
    
    r.draw_text(26, 192, "SYSTEM", COLOR_TEXT_DIM, bold=True)
    r.draw_text(98, 192, "SD: SF Mono 8x16 4-bit AA", ACCENT_PASS, bold=False)
    r.draw_text(26, 210, "Park ROM", COLOR_TEXT_DIM, bold=False)
    r.draw_text(98, 210, "T64STATUS1", COLOR_TEXT_DIM, bold=False)
    r.draw_text(180, 210, "FB: 153.6 KB", COLOR_TEXT_DIM, bold=False)
    r.draw_beat(is_park=True, phase_pass=True)
    write_png(out_dir / "mock_park_idle_320x240.png", 320, 240, r.pixels)
    
    # Mock Workload Run 320x64
    r = Renderer(320, 64, reg_7x14, bold_7x14)
    r.draw_text(26, 5, "synthetic     0dd6047f", COLOR_TEXT_WHITE, bold=True)
    r.draw_text(221, 5, "14:20:00", COLOR_TEXT_DIM, bold=False)
    r.draw_text(26, 20, "RUN", ACCENT_RUN, bold=True)
    r.draw_text(86, 20, "Tokens: 128 / 256", COLOR_TEXT_MUTED, bold=False)
    r.draw_bar(26, 35, 268, 6, 128, 256, ACCENT_RUN, COLOR_TRACK_BG)
    r.draw_text(26, 47, "P:1/1", COLOR_TEXT_MUTED, bold=False)
    r.draw_text(84, 47, "42.1 ms/t", COLOR_TEXT_MUTED, bold=False)
    r.draw_text(162, 47, "PI:1.2M", COLOR_TEXT_MUTED, bold=False)
    r.draw_text(236, 47, "RUNNING", ACCENT_RUN, bold=True)
    r.draw_beat(is_park=False, phase_pass=False)
    write_png(out_dir / "mock_workload_run_320x64.png", 320, 64, r.pixels)
    
    # Mock Workload Pass 320x64
    r = Renderer(320, 64, reg_7x14, bold_7x14)
    r.draw_text(26, 5, "synthetic     0dd6047f", COLOR_TEXT_WHITE, bold=True)
    r.draw_text(221, 5, "14:20:00", COLOR_TEXT_DIM, bold=False)
    r.draw_text(26, 20, "DONE", ACCENT_PASS, bold=True)
    r.draw_text(86, 20, "Tokens: 256 / 256", COLOR_TEXT_MUTED, bold=False)
    r.draw_bar(26, 35, 268, 6, 256, 256, ACCENT_PASS, COLOR_TRACK_BG)
    r.draw_text(26, 47, "P:1/1", COLOR_TEXT_MUTED, bold=False)
    r.draw_text(84, 47, "41.8 ms/t", COLOR_TEXT_MUTED, bold=False)
    r.draw_text(162, 47, "PI:1.2M", COLOR_TEXT_MUTED, bold=False)
    r.draw_text(236, 47, "PASS", ACCENT_PASS, bold=True)
    r.draw_beat(is_park=False, phase_pass=True)
    write_png(out_dir / "mock_workload_pass_320x64.png", 320, 64, r.pixels)
    print("Mocks rendered successfully.")

if __name__ == "__main__":
    main()
