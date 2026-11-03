#include "../renderer.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    free(memory);
    puts("PASS inline/style/UTF8/wrapping/guard/render");
    return 0;
}
