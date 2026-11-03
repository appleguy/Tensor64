#include "renderer.h"
#include <ctype.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/* Purpose-built display grammar; see PROJECT_RULES.md for intentional scope. */
enum {
    PAPER=0xF8F9F8, INK=0x182636, MUTED=0x5B6975, ACCENT=0x197795,
    RULE=0xCED8DC, QUOTE=0xE9F2F4, CODE_BG=0xEBF0F3, CODE_INK=0x283F50
};
typedef struct {const char *p; size_t n;} slice;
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

static int table_row(t64_canvas *c,slice line,int columns,int x,int y,int w,
                     bool header,int alternate) {
    slice parts[8]={{0}};
    int n=cells(line,parts,columns);
    int row_height=0,col_width=w/columns;
    t64_font face=T64_FONT_UI;
    for (int i=0;i<columns;i++) {
        slice cell=i<n?parts[i]:(slice){"",0};
        int h=t64_draw_wrapped(NULL,cell.p,cell.n,x+i*col_width+14,y+9,
                               col_width-25,face,header?INK:MUTED,5,
                               header?T64_STYLE_STRONG:0)-y+9;
        if (h>row_height) row_height=h;
    }
    if (row_height<39) row_height=39;
    if (c && (alternate || header))
        t64_fill_rect(c,x,y,w,row_height,header?0xE3ECF1:0xF0F4F5);
    for (int i=0;i<columns;i++) {
        slice cell=i<n?parts[i]:(slice){"",0};
        t64_draw_wrapped(c,cell.p,cell.n,x+i*col_width+14,y+9,
                         col_width-25,face,header?INK:MUTED,5,
                         header?T64_STYLE_STRONG:0);
        if (i && c) t64_fill_rect(c,x+i*col_width,y,1,row_height,RULE);
    }
    t64_draw_rule(c,x,y+row_height-1,w,RULE);
    return y+row_height;
}
static int render_table(t64_canvas *c,slice first,const char **cursor,
                        const char *end,int x,int y,int w) {
    slice col[8];
    int n=cells(first,col,8);
    if (n<2) return y;
    y=table_row(c,first,n,x,y,w,true,0);
    int row=0;
    /* Consume the separator and following table rows. */
    next_line(cursor,end);
    while (*cursor<end) {
        const char *saved=*cursor;
        slice s=next_line(cursor,end);
        if (!trim(s).n || !has_pipe(s)) {*cursor=saved;break;}
        y=table_row(c,s,n,x,y,w,false,(row++&1)==0);
    }
    return y+23;
}
int t64_render_markdown(t64_canvas *c,const char *md,size_t length,t64_report *report) {
    if (!c || !c->rgb || !md || length>1024u*1024u ||
        c->width<360 || c->height<240 || c->width>8192 || c->height>8192 ||
        c->stride < c->width*3) return -1;
    if (report) memset(report,0,sizeof(*report));
    c->glyphs=0;c->lines=0;c->clipped_runs=0;
    /* A narrow editorial measure is intentionally more readable than full-width text. */
    int maxw=c->width-96;
    if (maxw>1180) maxw=1180;
    int x=(c->width-maxw)/2;
    int y=47;
    t64_fill_rect(c,0,0,c->width,c->height,PAPER);
    t64_fill_rect(c,x,y-15,48,4,ACCENT);
    const char label[]="TENSOR64  /  COMPACT TEXT ENGINE";
    t64_draw_wrapped(c,label,sizeof(label)-1,x,y,maxw,T64_FONT_UI,ACCENT,0,0);
    y+=31;
    t64_draw_rule(c,x,y,maxw,RULE);
    y+=39;

    /* Cap scratch independently of the source document's total size. */
    enum { MAX_PARAGRAPH_BYTES = 32768 };
    char *paragraph=(char *)malloc(MAX_PARAGRAPH_BYTES+1);
    if (!paragraph) return -1;
    size_t used=0;
    const char *cur=md,*end=md+length;
    bool in_code=false;
    while (cur<end) {
        slice raw=next_line(&cur,end);
        slice line=trim(raw);
        if (prefix(line,"\x60\x60\x60") || prefix(line,"~~~")) {
            if (used) {
                y=t64_draw_wrapped(c,paragraph,used,x,y,maxw,T64_FONT_BODY,INK,9,0)+19;
                used=0;
            }
            if (!in_code) {
                y+=10;
                t64_fill_rect(c,x,y,maxw,31,0xDAE5EA);
                if (line.n>3) t64_draw_wrapped(c,line.p+3,line.n-3,x+19,y+6,
                    maxw-40,T64_FONT_UI,MUTED,0,T64_TEXT_LITERAL);
                y+=31;
            } else {
                t64_fill_rect(c,x,y,maxw,8,CODE_BG);
                y+=24;
            }
            in_code=!in_code;
            continue;
        }
        if (in_code) {
            t64_fill_rect(c,x,y,maxw,t64_font_height(T64_FONT_MONO)+8,CODE_BG);
            t64_draw_wrapped(c,raw.p,raw.n,x+19,y+4,maxw-39,
                             T64_FONT_MONO,CODE_INK,0,T64_TEXT_LITERAL);
            y+=t64_font_height(T64_FONT_MONO)+8;
            continue;
        }
        if (!line.n) {
            if (used) {
                y=t64_draw_wrapped(c,paragraph,used,x,y,maxw,T64_FONT_BODY,INK,9,0)+18;
                used=0;
            } else y+=5;
            continue;
        }
        const char *peek=cur;
        slice following=trim(next_line(&peek,end));
        bool pipe_table=has_pipe(line) && table_separator(following);
        bool new_block=block_start(line) || pipe_table;
        if (used && new_block) {
            y=t64_draw_wrapped(c,paragraph,used,x,y,maxw,T64_FONT_BODY,INK,9,0)+20;
            used=0;
        }
        if (pipe_table) {
            y=render_table(c,line,&cur,end,x,y,maxw);
        } else if (heading(line)) {
            int level=heading(line);
            slice text=trim((slice){line.p+level+1,line.n-(size_t)level-1});
            t64_font face=level==1?T64_FONT_TITLE:level==2?T64_FONT_HEADING:
                          level==3?T64_FONT_BODY:T64_FONT_UI;
            if (level<=2) y+=11;
            y=t64_draw_wrapped(c,text.p,text.n,x,y,maxw,face,
                               level==1?0x173B55:INK,level==1?9:5,
                               level==3?T64_STYLE_STRONG:0);
            y+=level==1?27:level==2?22:13;
            if (level==1) {t64_fill_rect(c,x,y-13,60,3,ACCENT);}
        } else if (rule_line(line)) {
            y+=10;t64_draw_rule(c,x,y,maxw,RULE);y+=25;
        } else if (prefix(line,"> ")) {
            slice t=trim((slice){line.p+2,line.n-2});
            int yy=t64_draw_wrapped(NULL,t.p,t.n,x+32,y+12,maxw-50,
                                     T64_FONT_BODY,MUTED,8,0);
            t64_fill_rect(c,x,y,5,yy-y+8,ACCENT);
            t64_fill_rect(c,x+5,y,maxw-5,yy-y+8,QUOTE);
            t64_draw_wrapped(c,t.p,t.n,x+32,y+12,maxw-50,T64_FONT_BODY,MUTED,8,0);
            y=yy+28;
        } else {
            bool ordered=false;
            size_t start=list_prefix(line,&ordered);
            if (start) {
                slice t=trim((slice){line.p+start,line.n-start});
                if (t.n>=4 && t.p[0]=='[' && (t.p[1]==' ' || t.p[1]=='x' || t.p[1]=='X')
                      && t.p[2]==']' && t.p[3]==' ') {
                    t64_fill_rect(c,x+9,y+9,19,19,RULE);
                    t64_fill_rect(c,x+11,y+11,15,15,PAPER);
                    if (t.p[1]!=' ') t64_fill_rect(c,x+13,y+13,11,11,ACCENT);
                    t.p+=4;t.n-=4;
                } else if (ordered) {
                    t64_draw_wrapped(c,line.p,start-1,x+4,y,40,T64_FONT_BODY,ACCENT,0,0);
                } else {
                    t64_fill_rect(c,x+14,y+15,8,8,ACCENT);
                }
                y=t64_draw_wrapped(c,t.p,t.n,x+50,y,maxw-50,T64_FONT_BODY,INK,8,0)+9;
            } else {
                if (used && used<MAX_PARAGRAPH_BYTES) paragraph[used++]=' ';
                if (line.n<=MAX_PARAGRAPH_BYTES-used) {
                    memcpy(paragraph+used,line.p,line.n);
                    used+=line.n;
                } else {
                    /* Oversized line: flush the buffered paragraph, then emit
                       the line in bounded chunks so one enormous block cannot
                       abort the whole render. */
                    if (used) {
                        y=t64_draw_wrapped(c,paragraph,used,x,y,maxw,
                                           T64_FONT_BODY,INK,9,0)+20;
                        used=0;
                    }
                    while (line.n>MAX_PARAGRAPH_BYTES) {
                        memcpy(paragraph,line.p,MAX_PARAGRAPH_BYTES);
                        y=t64_draw_wrapped(c,paragraph,MAX_PARAGRAPH_BYTES,x,y,
                                           maxw,T64_FONT_BODY,INK,9,0)+4;
                        line.p+=MAX_PARAGRAPH_BYTES;
                        line.n-=MAX_PARAGRAPH_BYTES;
                    }
                    memcpy(paragraph,line.p,line.n);
                    used=line.n;
                }
            }
        }
    }
    if (used) y=t64_draw_wrapped(c,paragraph,used,x,y,maxw,T64_FONT_BODY,INK,9,0)+14;
    free(paragraph);
    t64_draw_rule(c,x,y+19,maxw,RULE);
    const char footer[]="Hinted 4-bit fonts  /  compressed glyphs  /  software RGB";
    t64_draw_wrapped(c,footer,sizeof(footer)-1,x,y+32,maxw,
                     T64_FONT_UI,MUTED,0,0);
    y+=32+t64_font_height(T64_FONT_UI);
    if (report) {
        report->bottom=y;report->overflows=y>c->height-25;
        report->glyphs=c->glyphs;report->lines=c->lines;
        report->clipped_runs=c->clipped_runs;
    }
    return 0;
}
