#ifndef T64_VISITOR_KEYBOARD_H
#define T64_VISITOR_KEYBOARD_H
#include <stdbool.h>
#include "demo.h"

enum { VISITOR_LEFT=32, VISITOR_RIGHT=64, VISITOR_START=128 };
typedef struct {
    unsigned row, column, length;
    char prompt[DEMO_INPUT_MAX + 1];
} visitor_keyboard;
/* Five rows, ten columns; every selectable key is one printable ASCII byte. */
extern const char visitor_keys[5][11];
/* Returns true if text, selection, or application state changed. Only used
 * while the reusable convention shell is in DEMO_MENU. A inserts, B erases,
 * START submits through demo_submit; D-pad moves with wraparound. */
bool visitor_keyboard_step(visitor_keyboard *, demo *, unsigned buttons);
#endif
