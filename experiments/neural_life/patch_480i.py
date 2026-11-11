from pathlib import Path
p=Path("fine_world.h");s=p.read_text()
a="#ifndef LIFE_FINE_WIDE\n#define LIFE_FINE_WIDE 0\n#endif"
assert a in s
s=s.replace(a,a+"\n#ifndef LIFE_VIDEO_480I\n#define LIFE_VIDEO_480I 0\n#endif")
a="""#if LIFE_FINE_DOUBLE || LIFE_FINE_WIDE
            /* Native 1-cell-per-pixel image: no fake enlargement. */
            fb[(size_t)y*stride+x]=c;"""
assert a in s
s=s.replace(a,"""#if LIFE_VIDEO_480I
            /* 512x480 interlaced presentation of 512x240 biological cells */
            fb[(size_t)(y*2)*stride+x]=c;
            fb[(size_t)(y*2+1)*stride+x]=c;
#elif LIFE_FINE_DOUBLE || LIFE_FINE_WIDE
            fb[(size_t)y*stride+x]=c;""")
p.write_text(s)
p=Path("life_cursor.h");s=p.read_text()
a="#define LIFE_CUR_SCREEN_H 240"
assert a in s
p.write_text(s.replace(a,"#define LIFE_CUR_SCREEN_H (LIFE_VIDEO_480I?480:240)"))
p=Path("main.c");s=p.read_text()
a="#ifndef LIFE_FINE_WIDE\n#define LIFE_FINE_WIDE 0\n#endif"
assert a in s
s=s.replace(a,a+"\n#ifndef LIFE_VIDEO_480I\n#define LIFE_VIDEO_480I 0\n#endif")
a="#if LIFE_FINE_WIDE\n#define LIFE_SCREEN_W 512\n#define LIFE_SCREEN_H 240"
assert a in s
s=s.replace(a,"""#if LIFE_FINE_WIDE && LIFE_VIDEO_480I
#define LIFE_SCREEN_W 512
#define LIFE_SCREEN_H 480
#define LIFE_RESOLUTION RESOLUTION_512x480
#elif LIFE_FINE_WIDE
#define LIFE_SCREEN_W 512
#define LIFE_SCREEN_H 240""")
a="#if LIFE_FINE_WORLD && (LIFE_SCREEN_W != LIFE_FINE_W*(LIFE_FINE_W==128?2:1) || LIFE_SCREEN_H != 240)"
assert a in s
s=s.replace(a,"""#if LIFE_VIDEO_480I && (!LIFE_FINE_WIDE || LIFE_RDP_PALETTE)
#error "480i proof arm requires 512x240 tissue and CPU-painted fields; RDP resampling separately"
#endif
#if LIFE_FINE_WORLD && (LIFE_SCREEN_W != LIFE_FINE_W*(LIFE_FINE_W==128?2:1) || LIFE_SCREEN_H != (LIFE_VIDEO_480I?480:240))""")
a="""int x0=cx-r<0?0:cx-r,x1=cx+r>255?255:cx+r;
    int y0=cy-r<0?0:cy-r,y1=cy+r>239?239:cy+r;"""
assert a in s
s=s.replace(a,"""int x0=cx-r<0?0:cx-r;
    int x1=cx+r>=LIFE_SCREEN_W?LIFE_SCREEN_W-1:cx+r;
    int y0=cy-r<0?0:cy-r;
    int y1=cy+r>=LIFE_SCREEN_H?LIFE_SCREEN_H-1:cy+r;""")
p.write_text(s)
p=Path("Makefile");s=p.read_text()
a="LIFE_FINE_WIDE ?= 0";assert a in s
s=s.replace(a,a+"\nLIFE_VIDEO_480I ?= 0")
a="-DLIFE_FINE_WIDE=$(LIFE_FINE_WIDE)";assert a in s
s=s.replace(a,a+" -DLIFE_VIDEO_480I=$(LIFE_VIDEO_480I)")
p.write_text(s)
print("512x480 interlaced source variant")
