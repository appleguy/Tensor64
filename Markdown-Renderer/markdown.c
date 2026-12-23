#include "renderer.h"
#include <ctype.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Purpose-built display grammar; see PROJECT_RULES.md for intentional scope. */
enum {
    PAPER=0xF8F9F8, INK=0x182636, MUTED=0x5B6975, ACCENT=0x197795,
    RULE=0xCED8DC, QUOTE=0xE9F2F4, CODE_BG=0xEBF0F3, CODE_INK=0x283F50
};
typedef struct {const char *p; size_t n;} slice;
enum { DOC_TOP=117, PAGE_TOP=88, PAGE_MARGIN=70, TEXT_BYTES=32768 };

typedef struct {
    int capacity, origin, first, last;
    int keep_y, keep_height;
    size_t index, wanted;
    bool occupied;
} pagination;

typedef struct {
    t64_canvas *canvas;
    pagination *pages;
    int first, last, shift; /* visible document coordinates and their canvas offset */
} document;

static void place(pagination *p,int y,int height) {
    if (y+height>p->origin+p->capacity) {
        if (p->occupied) {
            if (p->index==p->wanted)
                p->last=y<p->origin+p->capacity?y:p->origin+p->capacity;
            p->index++;
        }
        p->origin=y;
    }
    if (p->index==p->wanted) p->first=p->origin;
    p->occupied=true;
}

static void band(document *d,int y,int height) {
    pagination *p=d->pages;
    if (!p) return;
    if (p->keep_height) {
        int start=p->keep_y, previous=p->keep_height;
        p->keep_height=0;
        if (y+height-start<=p->capacity) {
            place(p,start,y+height-start);
            return;
        }
        place(p,start,previous);
    }
    place(p,y,height);
}

/* Keep a heading, a fence label, or a table header with its next line when
   they fit together. The final pending band is flushed at end of input. */
static void keep_next(document *d,int y,int height) {
    pagination *p=d->pages;
    if (!p) return;
    if (p->keep_height) place(p,p->keep_y,p->keep_height);
    p->keep_y=y;
    p->keep_height=height;
}

/* Prefer a whole decorated block or row; a tall one can split between its
   aligned text lines. All columns in a table use the same line advance. */
static void lined_band(document *d,int y,int height,int text_y,int text_end,int advance) {
    if (d->pages && height>d->pages->capacity) {
        int bottom=y+height;
        for (int next=text_y+advance;next<text_end;next+=advance) {
            band(d,y,next-y);
            y=next;
        }
        height=bottom-y;
    }
    band(d,y,height);
}

static int visible_line(void *context,int y,int advance) {
    document *d=context;
    (void)advance;
    return y>=d->first && y<d->last?y+d->shift:-1;
}

static int place_line(void *context,int y,int advance) {
    band(context,y,advance);
    return -1;
}

static int wrap(document *d,slice s,int x,int y,int width,t64_font face,
                 uint32_t color,int extra,unsigned flags,bool split) {
    t64_line_map map=split && d->pages?place_line:d->canvas &&
                     d->last!=INT_MAX?visible_line:NULL;
    return t64_layout_wrapped(d->canvas,s.p,s.n,x,y,width,face,color,extra,flags,map,d);
}

static void rect(document *d,int x,int y,int w,int h,uint32_t color) {
    int top=y>d->first?y:d->first, bottom=y+h<d->last?y+h:d->last;
    if (top<bottom) t64_fill_rect(d->canvas,x,top+d->shift,w,bottom-top,color);
}

static slice trim(slice s) {
    while (s.n && (s.p[0]==' ' || s.p[0]=='\t')) {s.p++;s.n--;}
    while (s.n && (s.p[s.n-1]==' ' || s.p[s.n-1]=='\t' || s.p[s.n-1]=='\r')) s.n--;
    return s;
}
static slice next_line(const char **cursor,const char *end) {
    const char *start=*cursor;
    if (start>=end) return (slice){end,0};
    while (*cursor<end && **cursor!='\n') (*cursor)++;
    slice result={start,(size_t)(*cursor-start)};
    if (*cursor<end && **cursor=='\n') (*cursor)++;
    return result;
}
static bool prefix(slice s,const char *p) {
    size_t n=strlen(p);return s.n>=n && !memcmp(s.p,p,n);
}
static int heading(slice s) {
    int n=0;
    while ((size_t)n<s.n && n<6 && s.p[n]=='#') n++;
    return n>0 && (size_t)n<s.n && s.p[n]==' ' ? n : 0;
}
static bool rule_line(slice s) {
    if (s.n<3) return false;
    char kind=s.p[0];
    if (kind!='-' && kind!='*' && kind!='_') return false;
    size_t seen=0;
    for (size_t i=0;i<s.n;i++) {
        if (s.p[i]==kind) seen++;
        else if (s.p[i]!=' ') return false;
    }
    return seen>=3;
}
static size_t list_prefix(slice s,bool *ordered) {
    *ordered=false;
    if (s.n>=2 && (s.p[0]=='-' || s.p[0]=='+' || s.p[0]=='*') && s.p[1]==' ')
        return 2;
    size_t i=0;
    while (i<s.n && i<5 && isdigit((unsigned char)s.p[i])) i++;
    if (i>0 && i+1<s.n && (s.p[i]=='.' || s.p[i]==')') && s.p[i+1]==' ') {
        *ordered=true;
        return i+2;
    }
    return 0;
}
static bool block_start(slice s) {
    s=trim(s);
    bool ordered=false;
    return heading(s)>0 || prefix(s,"> ") || prefix(s,"~~~") ||
           prefix(s,"\x60\x60\x60") || rule_line(s) ||
           list_prefix(s,&ordered)!=0;
}
static int cells(slice line,slice *out,int cap) {
    int n=0;
    line=trim(line);
    if (line.n && line.p[0]=='|') {line.p++;line.n--;}
    if (line.n && line.p[line.n-1]=='|') line.n--;
    const char *start=line.p,*end=line.p+line.n;
    for (const char *p=start;p<=end && n<cap;p++) {
        if (p==end || *p=='|') {
            out[n++]=trim((slice){start,(size_t)(p-start)});
            if (p==end) break;
            start=p+1;
        }
    }
    return n;
}
static bool table_separator(slice line) {
    slice parts[8];
    int n=cells(line,parts,8);
    if (n<2) return false;
    for (int k=0;k<n;k++) {
        size_t dash=0;
        for (size_t j=0;j<parts[k].n;j++) {
            char ch=parts[k].p[j];
            if (ch=='-') dash++;
            else if (ch!=':' && ch!=' ') return false;
        }
        if (dash<3) return false;
    }
    return true;
}
static bool has_pipe(slice s) {
    return memchr(s.p,'|',s.n)!=NULL;
}

static int text_height(slice s,int width,t64_font face,int extra,unsigned flags) {
    document measure={.last=INT_MAX};
    return wrap(&measure,s,0,0,width,face,0,extra,flags,false);
}

static int table_row(document *d,slice line,int columns,int x,int y,int w,
                     bool header,int alternate) {
    slice parts[8]={{0}};
    int n=cells(line,parts,columns);
    int row_height=0,col_width=w/columns;
    t64_font face=T64_FONT_UI;
    for (int i=0;i<columns;i++) {
        slice cell=i<n?parts[i]:(slice){"",0};
        int h=18+text_height(cell,col_width-25,face,5,
                             header?T64_STYLE_STRONG:0);
        if (h>row_height) row_height=h;
    }
    if (row_height<39) row_height=39;
    if (header && d->pages && row_height<=d->pages->capacity) keep_next(d,y,row_height);
    else lined_band(d,y,row_height,y+9,y+row_height-9,t64_font_height(face)+5);
    if (alternate || header) rect(d,x,y,w,row_height,header?0xE3ECF1:0xF0F4F5);
    for (int i=0;d->canvas && i<columns;i++) {
        slice cell=i<n?parts[i]:(slice){"",0};
        wrap(d,cell,x+i*col_width+14,y+9,col_width-25,face,header?INK:MUTED,5,
             header?T64_STYLE_STRONG:0,false);
        if (i) rect(d,x+i*col_width,y,1,row_height,RULE);
    }
    rect(d,x,y+row_height-1,w,2,RULE);
    return y+row_height;
}
static int render_table(document *d,slice first,const char **cursor,
                        const char *end,int x,int y,int w) {
    slice col[8];
    int n=cells(first,col,8);
    if (n<2) return y;
    y=table_row(d,first,n,x,y,w,true,0);
    int row=0;
    /* Consume the separator and following table rows. */
    next_line(cursor,end);
    while (*cursor<end) {
        const char *saved=*cursor;
        slice s=next_line(cursor,end);
        if (!trim(s).n || !has_pipe(s)) {*cursor=saved;break;}
        y=table_row(d,s,n,x,y,w,false,(row++&1)==0);
    }
    return y+23;
}
static int render_body(document *d,const char *md,size_t length,int x,int w) {
    int y=DOC_TOP;
    char *paragraph=malloc(TEXT_BYTES);
    if (!paragraph) return -1;
    size_t used=0;
    const char *cur=md,*end=md+length;
    bool in_code=false;
    while (cur<end && y<d->last) {
        slice raw=next_line(&cur,end);
        slice line=trim(raw);
        if (prefix(line,"\x60\x60\x60") || prefix(line,"~~~")) {
            if (used) {
                y=wrap(d,(slice){paragraph,used},x,y,w,T64_FONT_BODY,INK,9,0,true)+19;
                used=0;
            }
            if (!in_code) {
                y+=10;
                slice label={line.p+3,line.n-3};
                int height=label.n?8+text_height(label,w-40,T64_FONT_UI,0,T64_TEXT_LITERAL):31;
                if (height<31) height=31;
                if (d->pages && height<=d->pages->capacity) keep_next(d,y,height);
                else lined_band(d,y,height,y+6,y+height-2,t64_font_height(T64_FONT_UI));
                rect(d,x,y,w,height,0xDAE5EA);
                if (label.n && d->canvas) wrap(d,label,x+19,y+6,w-40,T64_FONT_UI,
                                               MUTED,0,T64_TEXT_LITERAL,false);
                y+=height;
            } else {
                rect(d,x,y,w,8,CODE_BG);
                y+=24;
            }
            in_code=!in_code;
            continue;
        }
        if (in_code) {
            int height=8+text_height(raw,w-39,T64_FONT_MONO,0,T64_TEXT_LITERAL);
            lined_band(d,y,height,y+4,y+height-4,t64_font_height(T64_FONT_MONO));
            rect(d,x,y,w,height,CODE_BG);
            if (d->canvas) wrap(d,raw,x+19,y+4,w-39,T64_FONT_MONO,
                                CODE_INK,0,T64_TEXT_LITERAL,false);
            y+=height;
            continue;
        }
        if (!line.n) {
            if (used) {
                y=wrap(d,(slice){paragraph,used},x,y,w,T64_FONT_BODY,INK,9,0,true)+18;
                used=0;
            } else y+=5;
            continue;
        }
        const char *peek=cur;
        slice following=trim(next_line(&peek,end));
        bool pipe_table=has_pipe(line) && table_separator(following);
        bool new_block=block_start(line) || pipe_table;
        if (used && new_block) {
            y=wrap(d,(slice){paragraph,used},x,y,w,T64_FONT_BODY,INK,9,0,true)+20;
            used=0;
        }
        if (pipe_table) {
            y=render_table(d,line,&cur,end,x,y,w);
        } else if (heading(line)) {
            int level=heading(line);
            slice text=trim((slice){line.p+level+1,line.n-(size_t)level-1});
            t64_font face=level==1?T64_FONT_TITLE:level==2?T64_FONT_HEADING:
                          level==3?T64_FONT_BODY:T64_FONT_UI;
            int top=y, extra=level==1?9:5, flags=level==3?T64_STYLE_STRONG:0;
            if (level<=2) y+=11;
            int after=y+text_height(text,w,face,extra,flags);
            int height=after-top+(level==1?17:0);
            if (d->pages && height<=d->pages->capacity) keep_next(d,top,height);
            else lined_band(d,top,height,y,after,t64_font_height(face)+extra);
            if (d->canvas) wrap(d,text,x,y,w,face,level==1?0x173B55:INK,extra,flags,false);
            y=after+(level==1?27:level==2?22:13);
            if (level==1) rect(d,x,y-13,60,3,ACCENT);
        } else if (rule_line(line)) {
            y+=10;band(d,y,2);rect(d,x,y,w,2,RULE);y+=25;
        } else if (prefix(line,"> ")) {
            slice t=trim((slice){line.p+2,line.n-2});
            int yy=y+12+text_height(t,w-50,T64_FONT_BODY,8,0);
            lined_band(d,y,yy-y+8,y+12,yy,t64_font_height(T64_FONT_BODY)+8);
            rect(d,x,y,5,yy-y+8,ACCENT);
            rect(d,x+5,y,w-5,yy-y+8,QUOTE);
            if (d->canvas) wrap(d,t,x+32,y+12,w-50,T64_FONT_BODY,MUTED,8,0,false);
            y=yy+28;
        } else {
            bool ordered=false;
            size_t start=list_prefix(line,&ordered);
            if (start) {
                slice t=trim((slice){line.p+start,line.n-start});
                bool task=t.n>=4 && t.p[0]=='[' && (t.p[1]==' ' || t.p[1]=='x' || t.p[1]=='X')
                          && t.p[2]==']' && t.p[3]==' ';
                /* Unkerned advances bound the marker width. Its single line
                   shares the first item's text band in the page layout. */
                int marker_width=0;
                if (ordered && !task)
                    for (size_t i=0;i<start-1;i++)
                        marker_width+=t64_font_advance(T64_FONT_BODY,(unsigned char)line.p[i]);
                int text_offset=marker_width+14>50?marker_width+14:50;
                int indent_limit=w-text_offset-70;
                /* Keep a nested list's horizontal offset on wrapped pages. */
                int indent=0;
                for (const char *p=raw.p;p<line.p && indent<indent_limit;p++)
                    indent+=*p=='\t'?48:12;
                if (indent>indent_limit) indent=indent_limit;
                if (task) {
                    rect(d,x+indent+9,y+9,19,19,RULE);
                    rect(d,x+indent+11,y+11,15,15,PAPER);
                    if (t.p[1]!=' ') rect(d,x+indent+13,y+13,11,11,ACCENT);
                    t.p+=4;t.n-=4;
                } else if (ordered) {
                    if (d->canvas) wrap(d,(slice){line.p,start-1},x+indent+4,y,marker_width,
                                       T64_FONT_BODY,ACCENT,0,0,false);
                } else {
                    rect(d,x+indent+14,y+15,8,8,ACCENT);
                }
                y=wrap(d,t,x+indent+text_offset,y,w-indent-text_offset,T64_FONT_BODY,INK,8,0,true)+9;
            } else {
                if (used && used<TEXT_BYTES) paragraph[used++]=' ';
                if (line.n<=TEXT_BYTES-used) {
                    memcpy(paragraph+used,line.p,line.n);
                    used+=line.n;
                } else {
                    /* Oversized line: flush the buffered paragraph, then emit
                       the line in bounded chunks so one enormous block cannot
                       abort the whole render. */
                    if (used) {
                        y=wrap(d,(slice){paragraph,used},x,y,w,T64_FONT_BODY,INK,9,0,true)+20;
                        used=0;
                    }
                    if (line.n>TEXT_BYTES) {
                        y=wrap(d,line,x,y,w,T64_FONT_BODY,INK,9,0,true)+4;
                        continue;
                    }
                    memcpy(paragraph,line.p,line.n);
                    used=line.n;
                }
            }
        }
    }
    if (used && y<d->last) y=wrap(d,(slice){paragraph,used},x,y,w,T64_FONT_BODY,INK,9,0,true)+14;
    free(paragraph);
    if (d->pages && d->pages->keep_height)
        place(d->pages,d->pages->keep_y,d->pages->keep_height);
    return y;
}

static bool geometry(const char *md,size_t length,int width,int height) {
    return md && length<=1024u*1024u && width>=360 && width<=8192 &&
           height>=240 && height<=8192;
}

static bool draw_target(const t64_canvas *c,const char *md,size_t length) {
    return c && c->rgb && geometry(md,length,c->width,c->height) && c->stride>=c->width*3;
}

static int content_width(int width) {return width-96<1180?width-96:1180;}

static int label_width(const char *s) {
    int width=0;
    for (;*s;s++) width+=t64_font_advance(T64_FONT_UI,(uint16_t)(unsigned char)*s);
    return width;
}

static void header(t64_canvas *c,int x,int w) {
    const char *label="TENSOR64  /  COMPACT TEXT ENGINE";
    if (label_width(label)>w) label="TENSOR64";
    c->glyphs=0;c->lines=0;c->clipped_runs=0;
    t64_fill_rect(c,0,0,c->width,c->height,PAPER);
    t64_fill_rect(c,x,32,48,4,ACCENT);
    t64_draw_wrapped(c,label,strlen(label),x,47,w,T64_FONT_UI,ACCENT,0,0);
    t64_draw_rule(c,x,78,w,RULE);
}

static const char footer_label[]="Hinted 4-bit fonts  /  compressed glyphs  /  software RGB";

static bool fits_footer(int width,int height,int y) {
    int rows=text_height((slice){footer_label,sizeof(footer_label)-1},width,T64_FONT_UI,0,0);
    return y+32+rows<=height-25;
}

static int footer(t64_canvas *c,int x,int w,int y) {
    t64_draw_rule(c,x,y+19,w,RULE);
    return t64_draw_wrapped(c,footer_label,sizeof(footer_label)-1,x,y+32,w,T64_FONT_UI,MUTED,0,0);
}

static int navigation(t64_canvas *c,int x,int w,size_t page,size_t pages) {
    int y=c->height-25-t64_font_height(T64_FONT_UI);
    const char *prev="< Previous", *next="Next >";
    char label[64];
    snprintf(label,sizeof(label),"Page %zu of %zu",page+1,pages);
    int side=(w-label_width(label))/2;
    if (label_width(prev)+8>side) prev="<";
    if (label_width(next)+8>side) next=">";
    t64_draw_rule(c,x,y-13,w,RULE);
    t64_draw_wrapped(c,label,strlen(label),x+side,y,w,T64_FONT_UI,MUTED,0,0);
    if (page) t64_draw_wrapped(c,prev,strlen(prev),x,y,w,T64_FONT_UI,ACCENT,0,0);
    if (page+1<pages) t64_draw_wrapped(c,next,strlen(next),x+w-label_width(next),y,w,T64_FONT_UI,ACCENT,0,0);
    return c->height-25;
}

static void report_render(const t64_canvas *c,int bottom,t64_report *r) {
    if (r) *r=(t64_report){bottom,bottom>c->height-25,c->lines,c->glyphs,c->clipped_runs};
}

int t64_render_markdown(t64_canvas *c,const char *md,size_t length,t64_report *report) {
    if (!draw_target(c,md,length)) return -1;
    int w=content_width(c->width), x=(c->width-w)/2;
    document d={.canvas=c,.last=INT_MAX};
    header(c,x,w);
    int y=render_body(&d,md,length,x,w);
    if (y<0) return -1;
    report_render(c,footer(c,x,w,y),report);
    return 0;
}

static int measure(const char *md,size_t length,int width,int height,pagination *p,
                   size_t *pages) {
    int w=content_width(width), x=(width-w)/2;
    document d={.pages=p,.last=INT_MAX};
    p->capacity=height-PAGE_TOP-PAGE_MARGIN;
    p->origin=p->first=DOC_TOP;
    int finish=render_body(&d,md,length,x,w);
    if (finish<0) return -1;
    if (p->index==p->wanted) p->last=p->origin+p->capacity;
    *pages=fits_footer(w,height,finish)?1:p->index+1;
    return finish;
}

int t64_measure_markdown(const char *md,size_t length,int width,int height,size_t *pages) {
    if (!pages || !geometry(md,length,width,height)) return -1;
    pagination p={0};
    return measure(md,length,width,height,&p,pages)<0?-1:0;
}

int t64_render_markdown_page(t64_canvas *c,const char *md,size_t length,size_t page,
                             t64_report *report,size_t *pages) {
    if (!draw_target(c,md,length)) return -1;
    pagination p={.wanted=page};
    size_t count;
    int finish=measure(md,length,c->width,c->height,&p,&count);
    if (finish<0) return -1;
    if (pages) *pages=count;
    if (page>=count) return -1;
    int w=content_width(c->width), x=(c->width-w)/2;
    if (fits_footer(w,c->height,finish))
        return t64_render_markdown(c,md,length,report);

    document d={.canvas=c,.first=p.first,.last=p.last,.shift=PAGE_TOP-p.first};
    header(c,x,w);
    if (render_body(&d,md,length,x,w)<0) return -1;
    int bottom=count==1?(finish<p.last?finish:p.last)+d.shift:navigation(c,x,w,page,count);
    if (count==1 && fits_footer(w,c->height,bottom)) bottom=footer(c,x,w,bottom);
    report_render(c,bottom,report);
    return 0;
}
