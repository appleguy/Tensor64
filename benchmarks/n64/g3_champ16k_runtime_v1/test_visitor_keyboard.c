#include "visitor_keyboard.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static const demo_question questions[] = {{"short", "unused", 64}};
static const demo_assets assets = {.menu=questions, .menu_count=1};
static bool begin(const uint8_t *s, size_t n, unsigned cap) {
    assert(n==2 && !memcmp(s,"ab",2) && cap==64); return true;
}
static int next(unsigned *id, char piece[DEMO_PIECE_MAX]) {
    (void)id; (void)piece; return 2;
}
static const demo_backend_api backend={begin,next,0,"test"};
int main(void) {
    demo d; visitor_keyboard k={0}; demo_init(&d,&assets,&backend);
    assert(!visitor_keyboard_step(&k,&d,DEMO_A));
    demo_tick(&d,0,0,DEMO_ANY); assert(d.state==DEMO_MENU);
    assert(!visitor_keyboard_step(&k,&d,VISITOR_START));
    assert(visitor_keyboard_step(&k,&d,DEMO_A));
    assert(visitor_keyboard_step(&k,&d,VISITOR_RIGHT));
    assert(visitor_keyboard_step(&k,&d,DEMO_A));
    assert(!strcmp(k.prompt,"ab"));
    assert(visitor_keyboard_step(&k,&d,DEMO_B)); assert(!strcmp(k.prompt,"a"));
    assert(visitor_keyboard_step(&k,&d,DEMO_A));
    assert(visitor_keyboard_step(&k,&d,VISITOR_START|DEMO_A));
    assert(d.state==DEMO_LIVE && !strcmp(d.question,"ab") && !k.length);
    demo_tick(&d,1,1,0); assert(d.state==DEMO_RETURN && !strcmp(d.result,"EOS"));
    demo_tick(&d,2,2,DEMO_A); assert(d.state==DEMO_MENU);
    assert(visitor_keyboard_step(&k,&d,DEMO_UP)); assert(k.row==4);
    assert(visitor_keyboard_step(&k,&d,VISITOR_LEFT)); assert(k.column==9);
    assert(!visitor_keyboard_step(&k,&d,DEMO_UP|DEMO_DOWN));
    memset(k.prompt,'x',DEMO_INPUT_MAX); k.prompt[DEMO_INPUT_MAX]=0; k.length=DEMO_INPUT_MAX;
    assert(!visitor_keyboard_step(&k,&d,DEMO_A));
    assert(visitor_keyboard_step(&k,&d,DEMO_B)); assert(k.length==DEMO_INPUT_MAX-1);
    assert(visitor_keyboard_step(&k,&d,DEMO_A)); assert(k.length==DEMO_INPUT_MAX);
    puts("PASS: controller input, submit to convention shell, EOS, wrap, bounds");
}
