from pathlib import Path
p=Path("main.c");s=p.read_text()
replacements={
 "uint16_t *screen=(uint16_t*)visible->buffer;":"uint16_t *screen=CachedAddr(visible->buffer);",
 "data_cache_hit_writeback(visible->buffer,visible->stride*LIFE_SCREEN_H);":"data_cache_hit_writeback(CachedAddr(visible->buffer),visible->stride*LIFE_SCREEN_H);",
 "data_cache_hit_invalidate((uint8_t*)visible->buffer+":"data_cache_hit_invalidate((uint8_t*)CachedAddr(visible->buffer)+",
 "(uint16_t*)visible->buffer+(size_t)y*(visible->stride/2)":"(uint16_t*)CachedAddr(visible->buffer)+(size_t)y*(visible->stride/2)",
 "(uint8_t*)visible->buffer+":"(uint8_t*)CachedAddr(visible->buffer)+",
 "life_cursor_restore((uint16_t*)visible->buffer,":"life_cursor_restore(CachedAddr(visible->buffer),",
 "life_cursor_draw((uint16_t*)visible->buffer,":"life_cursor_draw(CachedAddr(visible->buffer),",
 "life_fine_paint_band((uint16_t*)visible->buffer,":"life_fine_paint_band(CachedAddr(visible->buffer),",
 """    data_cache_hit_writeback((uint8_t*)tex.buffer+(size_t)first*tex.stride,
                             (size_t)rows*tex.stride);""":"""    /* surface_alloc(FMT_CI8) is KSEG1/uncached: no cache op on it.
       rdpq_tex_upload_sub reads the already-visible RDRAM bytes. */""",
}
for a,b in replacements.items():
 assert a in s,a
 s=s.replace(a,b)
# The initial graphics_fill_screen writes through the uncached allocation;
# a KSEG0 writeback here could overwrite its freshly cleared pixels.
a="""    graphics_fill_screen(visible,0x000000ff);
    data_cache_hit_writeback(CachedAddr(visible->buffer),visible->stride*LIFE_SCREEN_H);
    cpu_art_loop(visible);"""
assert a in s
s=s.replace(a,"""    graphics_fill_screen(visible,0x000000ff);
    /* graphics_fill_screen already populated physical RDRAM through the
       uncached alias. Subsequent CPU art accesses use KSEG0 + writeback. */
    cpu_art_loop(visible);""")
p.write_text(s)
print("fixed cached fb aliases and removed invalid tex KSEG1 cache ops")
