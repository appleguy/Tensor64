#include "../renderer.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void parse_test(const char *text,const char *plain,unsigned required_flag) {
    t64_unit units[256]={0};
    size_t n=t64_inline_parse(text,strlen(text),units,256,0);
    assert(n==strlen(plain));
    for (size_t j=0;j<n;j++) {
        assert(units[j].cp==(unsigned char)plain[j]);
        if (required_flag && plain[j]=='B')
            assert((units[j].style&required_flag)!=0);
    }
}

static size_t glyph_count(const char *ascii) {
    size_t count=0;
    for (;*ascii;ascii++) if (*ascii!=' ') count++;
    return count;
}

static void paging_test(void) {
    enum {W=720, TALL=4096, PAGE=400};
    static const char title[]="TENSOR64  /  COMPACT TEXT ENGINE";
    static const char footer[]="Hinted 4-bit fonts  /  compressed glyphs  /  software RGB";
    char md[2600], long_line[401];
    memset(long_line,'W',sizeof(long_line)-1);
    long_line[sizeof(long_line)-1]=0;
    int len=snprintf(md,sizeof(md),
                     "# Title\n\n%s\n\n> %s\n\n- Parent\n  - Nested %s\n\n"
                     "~~~c\n    %s\n~~~\n\n| Key | Value |\n| --- | --- |\n"
                     "| %s | Last word |\n\n## Tail\nDone.\n",
                     long_line,long_line,long_line,long_line,long_line);
    assert(len>0 && (size_t)len<sizeof(md));

    size_t bytes=(size_t)W*TALL*3;
    uint8_t *pixels=malloc(bytes);
    assert(pixels);
    t64_canvas c={.rgb=pixels,.width=W,.height=TALL,.stride=W*3};
    t64_report r;
    assert(t64_render_markdown(&c,md,(size_t)len,&r)==0);
    assert(!r.clipped_runs && !r.overflows);
    size_t body=r.glyphs-glyph_count(title)-glyph_count(footer);

    size_t pages;
    assert(t64_measure_markdown(md,(size_t)len,W,PAGE,&pages)==0 && pages>3);
    c.height=PAGE;
    size_t drawn=0, page_bytes=(size_t)W*PAGE*3;
    memset(pixels+page_bytes,0xa5,16);
    for (size_t i=0;i<pages;i++) {
        size_t reported;
        assert(t64_render_markdown_page(&c,md,(size_t)len,i,&r,&reported)==0);
        assert(reported==pages && !r.clipped_runs && !r.overflows);
        char label[32];
        snprintf(label,sizeof(label),"Page %zu of %zu",i+1,pages);
        size_t chrome=glyph_count(title)+glyph_count(label);
        if (i) chrome+=glyph_count("< Previous");
        if (i+1<pages) chrome+=glyph_count("Next >");
        assert(r.glyphs>chrome);
        drawn+=r.glyphs-chrome;
    }
    for (size_t i=0;i<16;i++) assert(pixels[page_bytes+i]==0xa5);
    assert(drawn==body);
    assert(t64_render_markdown_page(&c,md,(size_t)len,pages,&r,NULL)==-1);

    /* The five-digit marker must travel with its item, even at the page edge. */
    static const char ordered[]="- pre\n- pre\n- pre\n\n12345. tail\n";
    c.height=246;
    assert(t64_measure_markdown(ordered,sizeof(ordered)-1,W,c.height,&pages)==0 && pages==2);
    assert(t64_render_markdown_page(&c,ordered,sizeof(ordered)-1,0,&r,NULL)==0);
    assert(r.glyphs==glyph_count(title)+glyph_count("Page 1 of 2")+glyph_count("Next >")+6);
    assert(!r.clipped_runs && !r.overflows);
    assert(t64_render_markdown_page(&c,ordered,sizeof(ordered)-1,1,&r,NULL)==0);
    assert(r.glyphs==glyph_count(title)+glyph_count("Page 2 of 2")+glyph_count("< Previous")+13);
    assert(!r.clipped_runs && !r.overflows);

    c.width=360;
    c.height=PAGE;
    static const char bullet[]="\t\t\t\t\t- tail";
    static const char nested[]="\t\t\t\t\t99999) tail";
    assert(t64_render_markdown(&c,bullet,sizeof(bullet)-1,&r)==0);
    size_t bullet_lines=r.lines, bullet_glyphs=r.glyphs;
    assert(t64_render_markdown(&c,nested,sizeof(nested)-1,&r)==0);
    assert(r.lines==bullet_lines+1 && r.glyphs==bullet_glyphs+6);
    assert(!r.clipped_runs && !r.overflows);

    c.height=240;
    assert(t64_measure_markdown("Hello",5,c.width,c.height,&pages)==0 && pages==1);
    assert(t64_render_markdown_page(&c,"Hello",5,0,&r,NULL)==0);
    assert(!r.clipped_runs && !r.overflows);
    assert(t64_measure_markdown("\n\n\n",3,c.width,c.height,&pages)==0 && pages==1);
    assert(t64_render_markdown_page(&c,"\n\n\n",3,0,&r,NULL)==0);
    assert(!r.clipped_runs && !r.overflows);
    free(pixels);
}

int main(void) {
    parse_test("A **B** C","A B C",T64_STYLE_STRONG);
    parse_test("A [B](https://host/) C","A B C",T64_STYLE_LINK);
    parse_test("A `B` C","A B C",T64_STYLE_CODE);
    parse_test("A ~~B~~ C","A B C",T64_STYLE_STRIKE);
    parse_test("A &amp; B","A & B",0);
    parse_test("A \\* B","A * B",0);
    parse_test("A snake_case B","A snake_case B",0);
    t64_unit units[32];
    const char *unicode="“A” — ellipsis… → ✓";
    size_t n=t64_inline_parse(unicode,strlen(unicode),units,32,0);
    assert(n==19);
    assert(units[0].cp==0x201c);
    assert(units[2].cp==0x201d);
    assert(units[4].cp==0x2014);
    assert(units[n-1].cp==0x2713);
    const char bad[]={ (char)0xFF, 'X' };
    n=t64_inline_parse(bad,sizeof(bad),units,32,0);
    assert(n==2 && units[0].cp=='?' && units[1].cp=='X');
    assert(t64_font_height(T64_FONT_BODY)>=20);
    assert(t64_font_advance(T64_FONT_BODY,'W')>t64_font_advance(T64_FONT_BODY,'i'));

    enum {W=720,H=600};
    size_t sz=(size_t)W*H*3;
    uint8_t *memory=(uint8_t*)malloc(sz+32);
    assert(memory);
    memset(memory,0xA5,sz+32);
    t64_canvas c={.rgb=memory+16,.width=W,.height=H,.stride=W*3};
    t64_fill_rect(&c,-30,-20,W+100,H+100,0x123456);
    for (size_t j=0;j<16;j++) assert(memory[j]==0xA5 && memory[16+sz+j]==0xA5);
    assert(c.rgb[0]==0x12 && c.rgb[1]==0x34 && c.rgb[2]==0x56);
    int single=t64_draw_wrapped(NULL,"hi",2,0,0,300,T64_FONT_BODY,0,5,0);
    int wrapped=t64_draw_wrapped(NULL,"a very long sentence with lots of spaces",
                                40,0,0,90,T64_FONT_BODY,0,5,0);
    assert(wrapped>single);
    const char *md="# Title\n\nHello **world** with [links](https://example.com).\n"
                   "\n- First\n- Second\n\n| Col | Value |\n| --- | --- |\n| A | B |\n";
    t64_report result={0};
    assert(t64_render_markdown(&c,md,strlen(md),&result)==0);
    assert(result.bottom>100 && result.glyphs>30 && result.lines>5);
    for (size_t j=0;j<16;j++) assert(memory[j]==0xA5 && memory[16+sz+j]==0xA5);
    assert(t64_render_markdown(&c,md,1024u*1024u+1,&result)==-1);
    /* Deterministic byte fuzzing: malformed UTF-8, stray delimiters, NUL,
       empty lines, embedded Markdown syntax and capacity-limited output. */
    uint32_t rng=0x91E10DA5u;
    for (unsigned trial=0;trial<200;trial++) {
        char fuzz[257];
        rng=rng*1664525u+1013904223u;
        size_t fsz=(rng>>17)&255u;
        for (size_t j=0;j<fsz;j++) {
            rng=rng*1664525u+1013904223u;
            fuzz[j]=(char)(rng>>24);
        }
        struct {t64_unit u[8]; uint32_t guard;} small={.guard=0xDEADBEEFu};
        size_t need=t64_inline_parse(fuzz,fsz,small.u,8,0);
        assert(need<=fsz && small.guard==0xDEADBEEFu);
        assert(t64_draw_wrapped(NULL,fuzz,fsz,0,0,120,
                                T64_FONT_BODY,0,0,0)>=0);
        if ((trial&3u)==0u) {
            t64_report fuzz_result;
            assert(t64_render_markdown(&c,fuzz,fsz,&fuzz_result)==0);
        }
    }
    for (size_t j=0;j<16;j++) assert(memory[j]==0xA5 && memory[16+sz+j]==0xA5);
    /* Regression (SCO-489): unclosed '[' link lookahead must stay linear.
       A failed lookahead from one '[' proves every '[' before the same stop
       position fails identically; the old code rescanned that region for each
       bracket (O(n^2): 8000 brackets cost 14.3 ms, linear cost is ~0.03 ms). */
    parse_test("[ [x] y","[ [x] y",0);
    parse_test("[a](b","[a](b",0);
    n=t64_inline_parse(":[[[[[[ :",8,units,32,0);
    assert(n==8 && units[1].cp=='[' && units[6].cp=='[');
    {
        /* Throughput-growth gate, absolute machine speed independent. */
        size_t small_n=1000,big_n=32000;
        char *bline=(char*)malloc(big_n+2);
        assert(bline);
        bline[0]='\n';memset(bline+1,'[',big_n);bline[big_n+1]='\n';
        volatile clock_t sink=0;
        clock_t budget=clock();size_t iters=0;
        while (clock()-budget<CLOCKS_PER_SEC/100) {
            sink+=t64_inline_parse(bline,small_n+2,NULL,0,0);iters++;
        }
        double small_us=(double)(clock()-budget)*1e6/CLOCKS_PER_SEC/iters/small_n;
        iters=0;budget=clock();
        while (clock()-budget<CLOCKS_PER_SEC/100) {
            sink+=t64_inline_parse(bline,big_n+2,NULL,0,0);iters++;
        }
        double big_us=(double)(clock()-budget)*1e6/CLOCKS_PER_SEC/iters/big_n;
        assert(big_us<small_us*8.0); /* quadratic growth would exceed ~28x */
        free(bline);
    }
    /* Regression (SCO-489): one oversized paragraph must flush in bounded
       chunks and render; it must not abort the whole render with -1. */
    {
        size_t big=40000;
        char *doc=(char*)malloc(big+2);
        assert(doc);
        memset(doc,'a',big);doc[big]='\n';
        t64_report big_result;
        assert(t64_render_markdown(&c,doc,big+1,&big_result)==0);
        assert(big_result.glyphs>big);
        free(doc);
    }
    {
        /* Keep a long link destination hidden before and after a unit flush. */
        enum {CHUNK=32768};
        static const char heading[]="# [Title](";
        static const char compact[]="# [Title](x)";
        char *doc=malloc(2*CHUNK+32);
        assert(doc);
        memcpy(doc,heading,sizeof(heading)-1);
        size_t len=sizeof(heading)-1+CHUNK;
        memset(doc+sizeof(heading)-1,'x',CHUNK);
        doc[len++]=')';
        size_t pages;
        assert(t64_measure_markdown(doc,len,W,H,&pages)==0 && pages==1);
        t64_report long_link, short_link;
        assert(t64_render_markdown_page(&c,doc,len,0,&long_link,NULL)==0);
        assert(t64_render_markdown_page(&c,compact,sizeof(compact)-1,0,&short_link,NULL)==0);
        assert(long_link.bottom==short_link.bottom && long_link.glyphs==short_link.glyphs);

        static const char tail[]=" [End](";
        memset(doc,'a',CHUNK);
        memcpy(doc+CHUNK,tail,sizeof(tail)-1);
        size_t pos=CHUNK+sizeof(tail)-1;
        memset(doc+pos,'x',CHUNK);
        doc[pos+CHUNK]=')';
        int long_wrap=t64_draw_wrapped(NULL,doc,pos+CHUNK+1,0,0,600,T64_FONT_BODY,0,0,0);
        doc[pos+1]=')';
        int short_wrap=t64_draw_wrapped(NULL,doc,pos+2,0,0,600,T64_FONT_BODY,0,0,0);
        assert(long_wrap==short_wrap && long_wrap>H);
        free(doc);
    }
    free(memory);
    paging_test();
    puts("PASS inline/style/UTF8/wrapping/guard/render/paging");
    return 0;
}
