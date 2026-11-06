#ifndef T64_CONVENTION_DEMO_H
#define T64_CONVENTION_DEMO_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { DEMO_INPUT_MAX=512, DEMO_TEXT_MAX=4096, DEMO_PIECE_MAX=128,
       DEMO_UP=1, DEMO_DOWN=2, DEMO_A=4, DEMO_B=8, DEMO_ANY=16 };
typedef enum { DEMO_TITLE, DEMO_INTRO, DEMO_REPLAY, DEMO_MENU,
               DEMO_LIVE, DEMO_RETURN } demo_state;
typedef struct { const char *id, *text; unsigned cap; } demo_question;
typedef struct { unsigned id, end_ms; const char *text; } demo_recorded_token;
typedef struct {
    const char *name, *question;
    const demo_recorded_token *tokens;
    unsigned count, milli_tok_s;
} demo_replay;
typedef struct {
    const demo_question *menu; unsigned menu_count;
    const char *intro, *pick_question;
    const demo_replay *replays; unsigned replay_count;
} demo_assets;
/* Adapter owns console tokenization (including byte fallback), decoding and
 * e_step. Pass UTF-8 bytes, never host-tokenized IDs. next: -1 error, 0 pending,
 * 1 committed token, 2 EOS. The adapter must bound its own context and memory. */
typedef struct {
    bool (*begin)(const uint8_t *, size_t, unsigned cap);
    int (*next)(unsigned *id, char piece[DEMO_PIECE_MAX]);
    void (*cancel)(void);
    const char *identity;
} demo_backend_api;
extern const demo_backend_api demo_backend;
typedef struct {
    demo_state state;
    const demo_assets *assets;
    const demo_backend_api *backend;
    uint32_t (*clock)(void); /* console CP0 Count; sampled around synchronous next */
    uint64_t now_ms, entered_ms, idle_ms, live_ticks;
    uint32_t previous_count;
    unsigned selected, replay, committed, last_id, cap;
    bool count_ready, backend_active, truncated;
    char answer[DEMO_TEXT_MAX], question[DEMO_INPUT_MAX+1];
    const char *result;
} demo;
void demo_init(demo *, const demo_assets *, const demo_backend_api *);
void demo_tick(demo *, uint64_t ms, uint32_t count, unsigned buttons);
bool demo_submit(demo *, const uint8_t *, size_t);
const char *demo_state_name(demo_state);
/* One complete application frame after SC64 USB reassembly. */
bool demo_relay_frame(demo *, const uint8_t *, size_t);
#endif
