from pathlib import Path
p=Path("main.c");s=p.read_text()
anchor="#ifndef LIFE_RDP_PALETTE\n#define LIFE_RDP_PALETTE 0\n#endif"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+"""
#ifndef LIFE_FAST_INTERP
#define LIFE_FAST_INTERP 0
#endif
#ifndef LIFE_TEX_CACHED
#define LIFE_TEX_CACHED 0
#endif
#if LIFE_TEX_CACHED && LIFE_RDP_PALETTE
#error "CI8 texture cached CPU alias requires explicit RDP source flush and fencing"
#endif
""")
anchor="#if LIFE_FINE_WORLD\nstatic void write_fine_texture_band"
assert s.count(anchor)==1
s=s.replace(anchor,"""#if LIFE_FINE_WORLD
/* Reorganized bilinear interpolation: exact integer output, fewer
   per-pixel multiplications. Kept as a pure helper for native oracle tests. */
static inline int life_fast_light_interp(
        int a,int b,int c,int d,int fx,int fy){
    int upper=(a*256+(b-a)*fx)>>8;
    int lower=(c*256+(d-c)*fx)>>8;
    return (upper*(256-fy)+lower*fy)>>8;
}
static void write_fine_texture_band""")
needle='''    uint8_t *pixels=(uint8_t*)tex.buffer;
    for(int y=first;y<first+rows;y++){'''
assert s.count(needle)==1
s=s.replace(needle,'''#if LIFE_TEX_CACHED
    uint8_t *pixels=CachedAddr(tex.buffer);
#else
    uint8_t *pixels=(uint8_t*)tex.buffer;
#endif
    for(int y=first;y<first+rows;y++){''')
needle='''            int upper=((a*(256-fx)+b*fx)>>8);
            int lower=((c*(256-fx)+d*fx)>>8);
            int base=((upper*(256-fy)+lower*fy)>>8);'''
assert s.count(needle)==1
s=s.replace(needle,'''#if LIFE_FAST_INTERP
            int base=life_fast_light_interp(a,b,c,d,fx,fy);
#else
'''+needle+'''
#endif''')
needle='''        (const uint8_t*)tex.buffer,tex.stride,palette,version_cells,'''
assert s.count(needle)==2
s=s.replace(needle,'''#if LIFE_TEX_CACHED
        (const uint8_t*)CachedAddr(tex.buffer),tex.stride,palette,version_cells,
#else
'''+needle+'''
#endif''')
needle='''    write_texture();
    update_palette();
    cpu_draw_life(visible);'''
assert s.count(needle)==1
s=s.replace(needle,'''    write_texture();
    update_palette();
    cpu_draw_life(visible);''')
# In the initial draw cpu_draw_life() reads tex; only the fine-world
# branch needs producer alias; legacy branch untouched.
p.write_text(s)
p=Path("Makefile");s=p.read_text()
anchor="LIFE_FINE_WIDE ?= 0"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+"\nLIFE_FAST_INTERP ?= 0\nLIFE_TEX_CACHED ?= 0")
anchor="-DLIFE_FINE_WIDE=$(LIFE_FINE_WIDE)"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+" -DLIFE_FAST_INTERP=$(LIFE_FAST_INTERP) -DLIFE_TEX_CACHED=$(LIFE_TEX_CACHED)")
p.write_text(s)
print("Added fast exact bilinear interpolator and cached CI8 CPU-only path.")
