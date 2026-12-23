#include "renderer.h"
#include "mf_font.h"
#include "mf_kerning.h"
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/* Color is 0xRRGGBB. No OS, display or PNG APIs in the renderer. */
static const char *const names[] = {
    "t64_body25", "t64_ui19", "t64_title48", "t64_heading34",
    "t64_mono23", "t64_bold25", "t64_italic25"
};
static const struct mf_font_s *fonts[T64_FONT_COUNT];
static const struct mf_font_s *get_font(t64_font id) {
    if ((unsigned)id >= T64_FONT_COUNT) id = T64_FONT_BODY;
    if (!fonts[id]) fonts[id] = mf_find_font(names[id]);
    return fonts[id];
}

int t64_font_height(t64_font font) {
    const struct mf_font_s *f = get_font(font);
    return f ? f->line_height : 0;
}
int t64_font_advance(t64_font font, uint16_t cp) {
    const struct mf_font_s *f = get_font(font);
    return f ? mf_character_width(f, cp) : 0;
}

void t64_fill_rect(t64_canvas *c, int x, int y, int w, int h, uint32_t rgb) {
    if (!c || !c->rgb || c->width <= 0 || c->height <= 0 ||
        c->width > 16384 || c->height > 16384 || c->stride < c->width*3 ||
        w <= 0 || h <= 0) return;
    int64_t x2 = (int64_t)x+w, y2=(int64_t)y+h;
    if (x2 <= 0 || y2 <= 0 || x >= c->width || y >= c->height) return;
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x2 > c->width) x2 = c->width;
    if (y2 > c->height) y2 = c->height;
    for (int j=y; j<(int)y2; j++) {
        uint8_t *p = c->rgb + (size_t)j*c->stride + 3*(size_t)x;
        for (int i=x; i<(int)x2; i++,p+=3) {
            p[0]=(uint8_t)(rgb>>16); p[1]=(uint8_t)(rgb>>8); p[2]=(uint8_t)rgb;
        }
    }
}
void t64_draw_rule(t64_canvas *c, int x, int y, int w, uint32_t color) {
    t64_fill_rect(c,x,y,w,2,color);
}

static uint16_t next_cp(const char *src, size_t len, size_t *at) {
    const uint8_t *s=(const uint8_t *)src;
    uint32_t c=s[(*at)++];
    if (c < 0x80) return (uint16_t)c;
    if (c >= 0xC2 && c<=0xDF && *at < len &&
        (s[*at]&0xC0)==0x80) return (uint16_t)(((c&31)<<6)|(s[(*at)++]&63));
    if (c>=0xE0 && c<=0xEF && *at+1 < len &&
        (s[*at]&0xC0)==0x80 && (s[*at+1]&0xC0)==0x80) {
        uint32_t u=((c&15)<<12)|((s[*at]&63)<<6)|(s[*at+1]&63);
        if (u>=0x800 && (u<0xD800 || u>0xDFFF)) { *at+=2; return (uint16_t)u; }
    }
    /* Non-BMP glyphs and invalid UTF-8 fall back visibly. */
    if (c>=0xF0 && c<=0xF4)
        for (int j=0;j<3 && *at<len && (s[*at]&0xC0)==0x80;j++) (*at)++;
    return '?';
}
typedef struct {
    t64_unit *units;
    size_t capacity, count;
    void (*flush)(void *context,const t64_unit *units,size_t count);
    void *context;
} token_output;

static void emit(token_output *out,uint16_t cp,unsigned style) {
    if (out->flush && out->count==out->capacity) {
        out->flush(out->context,out->units,out->count);
        out->count=0;
    }
    if (out->units && out->count<out->capacity)
        out->units[out->count]=(t64_unit){cp,(uint8_t)(style&31)};
    out->count++;
}
static bool later(const char *p,size_t n,size_t i,const char *pattern,size_t plen) {
    for (size_t j=i;j+plen<=n;j++) if (!memcmp(p+j,pattern,plen)) return true;
    return false;
}
static void scan(const char *s,size_t len,token_output *out,unsigned style,unsigned flags,int depth) {
    size_t i=0;
    bool literal=(flags&T64_TEXT_LITERAL)!=0;
    /* A '[' before brk_end already failed link lookahead: no ']' or newline
       exists between, so every earlier '[' shares that failure. Avoids the
       O(n^2) repeated rescan of one shared region. Fresh per scan() call,
       because the link-text recursion uses different coordinates. */
    bool brk_known=false;
    size_t brk_end=0;
    while (i<len) {
        unsigned char ch=(unsigned char)s[i];
        if (!literal && ch=='\\' && i+1<len && strchr("\\\x60*_{}[]()#+-.!>~|",s[i+1])) {
            i++;
            size_t next=i; emit(out,next_cp(s,len,&next),style); i=next;
            continue;
        }
        if (!literal && ch==0x60 && ((style&T64_STYLE_CODE) || later(s,len,i+1,"\x60",1))) {
            style^=T64_STYLE_CODE; i++; continue;
        }
        if (!literal && !(style&T64_STYLE_CODE)) {
            if (i+1<len && ch=='*' && s[i+1]=='*' &&
                ((style&T64_STYLE_STRONG) || later(s,len,i+2,"**",2))) {
                style^=T64_STYLE_STRONG; i+=2; continue;
            }
            if (i+1<len && ch=='~' && s[i+1]=='~' &&
                ((style&T64_STYLE_STRIKE) || later(s,len,i+2,"~~",2))) {
                style^=T64_STYLE_STRIKE; i+=2; continue;
            }
            if ((ch=='*' || ch=='_') &&
                ((style&T64_STYLE_EM) || later(s,len,i+1,(ch=='*'?"*":"_"),1)) &&
                !(ch=='_' && i>0 && i+1<len &&
                  ((s[i-1]>='A'&&s[i-1]<='z') && (s[i+1]>='A'&&s[i+1]<='z')))) {
                style^=T64_STYLE_EM; i++; continue;
            }
            if (ch=='[' && depth<3) {
                if (brk_known && i<brk_end) {
                    /* Shared failure: emit '[' directly, no rescan. */
                } else {
                size_t end=i+1;
                while (end<len && s[end]!=']' && s[end]!='\n') end++;
                if (end+2<len && s[end]==']' && s[end+1]=='(') {
                    size_t stop=end+2;
                    while (stop<len && s[stop]!=')' && s[stop]!='\n') stop++;
                    if (stop<len && stop>end+2) {
                        scan(s+i+1,end-i-1,out,style|T64_STYLE_LINK,flags,depth+1);
                        i=stop+1;continue;
                    }
                }
                brk_known=true;brk_end=end;
                }
            }
            if (ch=='&') {
                static const struct {const char *ent;char chr;} entities[]={
                    {"&amp;",'&'},{"&lt;",'<'},{"&gt;",'>'},
                    {"&quot;",'"'},{"&apos;",'\''}
                };
                bool found=false;
                for (size_t j=0;j<sizeof(entities)/sizeof(entities[0]);j++) {
                    size_t n=strlen(entities[j].ent);
                    if (i+n<=len && !memcmp(s+i,entities[j].ent,n)) {
                        emit(out,(uint16_t)entities[j].chr,style);
                        i+=n;found=true;break;
                    }
                }
                if (found) continue;
            }
        }
        size_t next=i;
        uint16_t cp=next_cp(s,len,&next);
        i=next;
        if (cp=='\r') continue;
        emit(out,cp,style);
    }
}
size_t t64_inline_parse(const char *src,size_t len,t64_unit *out,size_t cap,unsigned flags) {
    if (!src || len>1024u*1024u) return 0;
    token_output output={.units=out,.capacity=cap};
    scan(src,len,&output,flags&31,flags,0);
    return output.count;
}

/* Direct-mapped, no-heap cache: expensive MCUFont optical kerning is computed
   once for hot pairs, shared by layout/paint and across document paragraphs. */
typedef struct {
    const struct mf_font_s *font;
    uint16_t a,b;
    int8_t value;
} kern_entry;
static kern_entry kern_cache[256];
static int kern(const struct mf_font_s *f,uint16_t a,uint16_t b) {
    if (!f || !a || !b || a==' ' || b==' ' || (f->flags & MF_FONT_FLAG_MONOSPACE))
        return 0;
    unsigned slot=((unsigned)a*37u+(unsigned)b*131u+(uintptr_t)f/16u)&255u;
    kern_entry *e=&kern_cache[slot];
    if (e->font==f && e->a==a && e->b==b) return e->value;
    int v=mf_compute_kerning(f,a,b);
    e->font=f;e->a=a;e->b=b;e->value=(int8_t)v;
    return v;
}

typedef struct {
    t64_canvas *canvas;
    uint32_t fg;
    int italic, top, ascent;
} paint;
static void pixels(int16_t x,int16_t y,uint8_t run,uint8_t alpha,void *arg) {
    paint *p=(paint*)arg;
    t64_canvas *c=p->canvas;
    if (!c || !c->rgb || alpha==0) return;
    if (p->italic) x+=(int16_t)((p->ascent-(y-p->top))/9);
    if (y<0 || y>=c->height || (int)x+run<=0 || x>=c->width) {
        c->clipped_runs++; return;
    }
    int x0=x, x1=x+run;
    if (x0<0) {x0=0;c->clipped_runs++;}
    if (x1>c->width) {x1=c->width;c->clipped_runs++;}
    uint8_t *dst=c->rgb+(size_t)y*c->stride+(size_t)x0*3u;
    int r=(int)((p->fg>>16)&255),g=(int)((p->fg>>8)&255),b=(int)(p->fg&255);
    if (alpha==255) {
        for (int j=x0;j<x1;j++,dst+=3) {
            dst[0]=(uint8_t)r;dst[1]=(uint8_t)g;dst[2]=(uint8_t)b;
        }
    } else {
        for (int j=x0;j<x1;j++,dst+=3) {
            dst[0]=(uint8_t)((dst[0]*(255-alpha)+r*alpha+127)/255);
            dst[1]=(uint8_t)((dst[1]*(255-alpha)+g*alpha+127)/255);
            dst[2]=(uint8_t)((dst[2]*(255-alpha)+b*alpha+127)/255);
        }
    }
}
static t64_font unit_font(t64_font base,uint8_t flags) {
    if (flags&T64_STYLE_CODE) return T64_FONT_MONO;
    if (base==T64_FONT_BODY && (flags&T64_STYLE_STRONG)) return T64_FONT_BOLD;
    if (base==T64_FONT_BODY && (flags&T64_STYLE_EM)) return T64_FONT_ITALIC;
    return base;
}
static int char_step(const t64_unit *u,t64_font base,
                     const struct mf_font_s *prev,uint16_t prev_cp,int *delta) {
    const struct mf_font_s *f=get_font(unit_font(base,u->style));
    if (!f) { *delta=0;return 0; }
    int k=f==prev ? kern(f,prev_cp,u->cp) : 0;
    *delta=k;
    int w=mf_character_width(f,u->cp);
    if ((u->style&T64_STYLE_STRONG) && f!=get_font(T64_FONT_BOLD)) w++;
    if ((u->style&T64_STYLE_EM) && f!=get_font(T64_FONT_ITALIC)) w+=2;
    return w+k;
}
static void draw_line(t64_canvas *c,const t64_unit *u,size_t start,size_t end,
                      int x,int y,t64_font base,uint32_t color) {
    const struct mf_font_s *prev=NULL;
    uint16_t prev_cp=0;
    for (size_t i=start;i<end;i++) {
        const struct mf_font_s *f=get_font(unit_font(base,u[i].style));
        if (!f) continue;
        int k=0;
        int step=char_step(&u[i],base,prev,prev_cp,&k);
        x+=k;
        uint32_t fg=(u[i].style&T64_STYLE_LINK)?0x157A9B:color;
        if ((u[i].style&T64_STYLE_EM) && f!=get_font(T64_FONT_ITALIC))
            fg=(u[i].style&T64_STYLE_LINK)?fg:0x41506E;
        int width=mf_character_width(f,u[i].cp);
        if (c && (u[i].style&T64_STYLE_CODE))
            t64_fill_rect(c,x-2,y+1,width+4,f->line_height-1,0xE8EFF3);
        if (c && u[i].cp!=' ' && u[i].cp!='\n') {
            paint p={c,fg,(u[i].style&T64_STYLE_EM)!=0 &&
                          f!=get_font(T64_FONT_ITALIC),y,f->height};
            mf_render_character(f,(int16_t)x,(int16_t)y,u[i].cp,pixels,&p);
            if ((u[i].style&T64_STYLE_STRONG) && f!=get_font(T64_FONT_BOLD))
                mf_render_character(f,(int16_t)(x+1),(int16_t)y,u[i].cp,pixels,&p);
            c->glyphs++;
        }
        if (c && (u[i].style&T64_STYLE_LINK))
            t64_fill_rect(c,x,y+f->baseline_y+2,width,1,fg);
        if (c && (u[i].style&T64_STYLE_STRIKE))
            t64_fill_rect(c,x,y+f->height/2,width,1,fg);
        x+=step-k;
        prev=f;prev_cp=u[i].cp;
    }
}
typedef struct {
    t64_canvas *canvas;
    int x,y,width,advance;
    t64_font font;
    uint32_t color;
    t64_line_map map;
    void *map_context;
} wrap_state;

static void layout_units(void *context,const t64_unit *u,size_t n) {
    wrap_state *state=context;
    t64_canvas *c=state->canvas;
    int y=state->y, advance=state->advance;
    t64_font base=state->font;
    size_t start=0;
    do {
        size_t i=start, last_space=(size_t)-1;
        int width=0;
        const struct mf_font_s *prev=NULL;
        uint16_t prev_cp=0;
        while (i<n && u[i].cp!='\n') {
            int k=0, step=char_step(&u[i],base,prev,prev_cp,&k);
            if (width+step>state->width && i>start) break;
            width+=step;
            if (u[i].cp==' ' || u[i].cp=='\t') last_space=i;
            prev=get_font(unit_font(base,u[i].style));
            prev_cp=u[i].cp;
            i++;
        }
        size_t end=i;
        if (i<n && u[i].cp!='\n' && last_space!=(size_t)-1 && last_space>start)
            end=last_space;
        while (end>start && (u[end-1].cp==' ' || u[end-1].cp=='\t')) end--;
        int paint_y=state->map?state->map(state->map_context,y,advance):y;
        if (c && (!state->map || paint_y>=0)) {
            draw_line(c,u,start,end,state->x,paint_y,base,state->color);
            c->lines++;
        }
        y+=advance;
        if (i<n && u[i].cp=='\n') start=i+1;
        else if (end<i) start=end+1;
        else start=i;
        while (start<n && u[start].cp==' ') start++;
    } while (start<n);
    state->y=y;
}

int t64_layout_wrapped(t64_canvas *c,const char *src,size_t len,
                       int x,int y,int max_width,t64_font base,
                       uint32_t color,int line_extra,unsigned flags,
                       t64_line_map map,void *context) {
    if (!src || max_width<=0 || len>1024u*1024u ||
        (c && (!c->rgb || c->width<=0 || c->height<=0 ||
               c->stride<c->width*3))) return y;
    int advance=t64_font_height(base);
    if (advance<1) return y;
    advance+=line_extra;
    if (advance<1) advance=1;
    enum { WRAP_UNITS=32768 };
    size_t capacity=len<WRAP_UNITS?len:WRAP_UNITS;
    t64_unit *units=malloc((capacity+1)*sizeof(*units));
    if (!units) return y;
    wrap_state state={c,x,y,max_width,advance,base,color,map,context};
    /* Chunk the visible units after parsing. A link target or inline style
       may span any number of bytes without crossing a parser boundary. */
    token_output out={units,capacity,0,layout_units,&state};
    scan(src,len,&out,flags&31,flags,0);
    layout_units(&state,units,out.count);
    free(units);
    return state.y;
}
int t64_draw_wrapped(t64_canvas *c,const char *src,size_t len,
                     int x,int y,int max_width,t64_font base,
                     uint32_t color,int line_extra,unsigned flags) {
    return t64_layout_wrapped(c,src,len,x,y,max_width,base,color,line_extra,
                              flags,NULL,NULL);
}
