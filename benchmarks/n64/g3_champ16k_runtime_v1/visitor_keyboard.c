#include "visitor_keyboard.h"
#include <string.h>

const char visitor_keys[5][11] = {
    "abcdefghij", "klmnopqrst", "uvwxyz0123", "456789.,?!", " -':;/()@#"
};

bool visitor_keyboard_step(visitor_keyboard *k, demo *d, unsigned buttons) {
    if (!k || !d || d->state != DEMO_MENU || k->row >= 5 || k->column >= 10 ||
        k->length > DEMO_INPUT_MAX || k->prompt[k->length] != 0) return false;
    bool changed = false;
    /* Opposing directions cancel, and one press cannot move on both axes. */
    if (!!(buttons & DEMO_UP) != !!(buttons & DEMO_DOWN)) {
        k->row = (k->row + ((buttons & DEMO_UP) ? 4 : 1)) % 5; changed = true;
    } else if (!!(buttons & VISITOR_LEFT) != !!(buttons & VISITOR_RIGHT)) {
        k->column = (k->column + ((buttons & VISITOR_LEFT) ? 9 : 1)) % 10; changed = true;
    }
    /* START has priority: the submitted text is exactly what was displayed. */
    if (buttons & VISITOR_START) {
        if (k->length && demo_submit(d, (const uint8_t *)k->prompt, k->length)) {
            memset(k, 0, sizeof(*k));
            return true;
        }
    } else if (buttons & DEMO_B) {
        if (k->length) { k->prompt[--k->length] = 0; changed = true; }
    } else if (buttons & DEMO_A) {
        if (k->length < DEMO_INPUT_MAX) {
            k->prompt[k->length++] = visitor_keys[k->row][k->column];
            k->prompt[k->length] = 0; changed = true;
        }
    }
    return changed;
}
