#!/usr/bin/env python3
"""Generate SF Mono packed 4-bit alpha bitmap atlases using CoreGraphics/CoreText on macOS."""
import os, sys, struct, ctypes
from pathlib import Path
from ctypes import c_void_p, c_char_p, c_int, c_size_t, c_double, Structure, POINTER, byref, c_uint32, c_uint8, c_ushort, c_long, c_bool

cg = ctypes.cdll.LoadLibrary('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics')
ct = ctypes.cdll.LoadLibrary('/System/Library/Frameworks/CoreText.framework/CoreText')
cf = ctypes.cdll.LoadLibrary('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')

kCFStringEncodingUTF8 = 0x08000100
cf.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_uint32]
cf.CFStringCreateWithCString.restype = c_void_p
cf.CFURLCreateWithFileSystemPath.argtypes = [c_void_p, c_void_p, c_int, c_int]
cf.CFURLCreateWithFileSystemPath.restype = c_void_p
cf.CFRelease.argtypes = [c_void_p]

cg.CGDataProviderCreateWithURL.argtypes = [c_void_p]
cg.CGDataProviderCreateWithURL.restype = c_void_p
cg.CGFontCreateWithDataProvider.argtypes = [c_void_p]
cg.CGFontCreateWithDataProvider.restype = c_void_p
ct.CTFontCreateWithGraphicsFont.argtypes = [c_void_p, c_double, c_void_p, c_void_p]
ct.CTFontCreateWithGraphicsFont.restype = c_void_p

cg.CGBitmapContextCreate.argtypes = [c_void_p, c_size_t, c_size_t, c_size_t, c_size_t, c_void_p, c_uint32]
cg.CGBitmapContextCreate.restype = c_void_p
cg.CGColorSpaceCreateDeviceGray.restype = c_void_p
cg.CGContextRelease.argtypes = [c_void_p]
cg.CGColorSpaceRelease.argtypes = [c_void_p]
cg.CGContextSetAllowsAntialiasing.argtypes = [c_void_p, c_int]
cg.CGContextSetShouldAntialias.argtypes = [c_void_p, c_int]
cg.CGContextSetAllowsFontSmoothing.argtypes = [c_void_p, c_int]
cg.CGContextSetShouldSmoothFonts.argtypes = [c_void_p, c_int]
cg.CGContextSetGrayFillColor.argtypes = [c_void_p, c_double, c_double]
cg.CGContextFillRect.argtypes = [c_void_p, c_void_p]

class CGPoint(Structure):
    _fields_ = [("x", c_double), ("y", c_double)]
class CGSize(Structure):
    _fields_ = [("width", c_double), ("height", c_double)]
class CGRect(Structure):
    _fields_ = [("origin", CGPoint), ("size", CGSize)]

ct.CTFontGetGlyphsForCharacters.argtypes = [c_void_p, POINTER(c_ushort), POINTER(c_ushort), c_long]
ct.CTFontGetGlyphsForCharacters.restype = c_bool
ct.CTFontDrawGlyphs.argtypes = [c_void_p, POINTER(c_ushort), POINTER(CGPoint), c_size_t, c_void_p]

def load_ct_font(font_path, pt_size):
    u_str = cf.CFStringCreateWithCString(None, str(font_path).encode('utf-8'), kCFStringEncodingUTF8)
    url = cf.CFURLCreateWithFileSystemPath(None, u_str, 0, 0)
    provider = cg.CGDataProviderCreateWithURL(url)
    cg_font = cg.CGFontCreateWithDataProvider(provider)
    ct_font = ct.CTFontCreateWithGraphicsFont(cg_font, c_double(pt_size), None, None)
    cf.CFRelease(u_str)
    cf.CFRelease(url)
    cf.CFRelease(provider)
    return ct_font

def render_font_atlas(font_path, cell_w, cell_h, pt_size, y_offset, out_bin_path):
    ct_font = load_ct_font(font_path, pt_size)
    cs = cg.CGColorSpaceCreateDeviceGray()
    bytes_per_row = (cell_w + 1) // 2
    header = struct.pack("4sBBBBBBBB", b"T64F", 1, 32, 96, cell_w, cell_h, bytes_per_row, 4, 0)
    glyph_data = bytearray()
    raw_buffer = (c_uint8 * (cell_w * cell_h))()
    rect = CGRect(CGPoint(0, 0), CGSize(cell_w, cell_h))
    
    for ch_code in range(32, 128):
        ctypes.memset(raw_buffer, 0, cell_w * cell_h)
        ctx = cg.CGBitmapContextCreate(raw_buffer, cell_w, cell_h, 8, cell_w, cs, 0)
        cg.CGContextSetAllowsAntialiasing(ctx, 1)
        cg.CGContextSetShouldAntialias(ctx, 1)
        cg.CGContextSetAllowsFontSmoothing(ctx, 1)
        cg.CGContextSetShouldSmoothFonts(ctx, 1)
        cg.CGContextSetGrayFillColor(ctx, c_double(0.0), c_double(1.0))
        cg.CGContextFillRect(ctx, byref(rect))
        cg.CGContextSetGrayFillColor(ctx, c_double(1.0), c_double(1.0))
        
        unichars = (c_ushort * 1)(ch_code)
        glyphs = (c_ushort * 1)()
        if ct.CTFontGetGlyphsForCharacters(ct_font, unichars, glyphs, 1):
            pos = CGPoint(0.0, y_offset)
            positions = (CGPoint * 1)(pos)
            ct.CTFontDrawGlyphs(ct_font, glyphs, positions, 1, ctx)
        cg.CGContextRelease(ctx)
        
        for row in range(cell_h - 1, -1, -1):
            row_bytes = bytearray(bytes_per_row)
            for col in range(cell_w):
                val = raw_buffer[row * cell_w + col]
                alpha4 = (val * 15 + 127) // 255
                byte_idx = col // 2
                if col % 2 == 0:
                    row_bytes[byte_idx] |= (alpha4 << 4)
                else:
                    row_bytes[byte_idx] |= (alpha4 & 0x0f)
            glyph_data.extend(row_bytes)
            
    cg.CGColorSpaceRelease(cs)
    cf.CFRelease(ct_font)
    out_bin_path = Path(out_bin_path)
    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_bin_path, "wb") as f:
        f.write(header + glyph_data)

def main():
    fonts_base = Path("/System/Applications/Utilities/Terminal.app/Contents/Resources/Fonts")
    reg_font = fonts_base / "SF-Mono-Regular.otf"
    semi_font = fonts_base / "SF-Mono-Semibold.otf"
    out_dir = Path("/Volumes/NVM/Tensor64-Private/working/fonts/sf-mono")
    render_font_atlas(reg_font, 7, 14, 11.2, 3.0, out_dir / "sf_mono_regular_7x14.bin")
    render_font_atlas(reg_font, 8, 16, 13.0, 3.5, out_dir / "sf_mono_regular_8x16.bin")
    render_font_atlas(semi_font, 7, 14, 11.2, 3.0, out_dir / "sf_mono_semibold_7x14.bin")
    render_font_atlas(semi_font, 8, 16, 13.0, 3.5, out_dir / "sf_mono_semibold_8x16.bin")

if __name__ == "__main__":
    main()
