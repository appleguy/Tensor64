#ifndef T64_REUSE_MARKS_H
#define T64_REUSE_MARKS_H

#include <stdbool.h>
#include <stdint.h>

enum { REUSE_TABLE = 1, REUSE_ATTENTION = 2 };
enum { REUSE_VALID = 0x54363452u, REUSE_WORDS = 8 };

struct reuse_sample {
    uint32_t address, expected;
};

struct reuse_object {
    uint32_t mark;
    uint32_t identity[REUSE_WORDS - 1];
    const struct reuse_sample *samples;
    unsigned count;
};

/* The caller owns BOOT and the idle PI. The write must be visible to subsequent
 * reads before it returns; the board adapter scopes ROM_WRITE_ENABLE. */
uint32_t reuse_read_word(uint32_t address);
void reuse_write_word(uint32_t address, uint32_t value);

static inline bool reuse_samples_match(const struct reuse_object *object)
{
    for (unsigned i = 0; i < object->count; ++i) {
        const struct reuse_sample *sample = &object->samples[i];
        if (reuse_read_word(sample->address) != sample->expected)
            return false;
    }
    return true;
}

static inline bool reuse_matches(const struct reuse_object *object, uint32_t magic)
{
    if (magic != REUSE_VALID)
        return false;
    for (unsigned i = 0; i < REUSE_WORDS - 1; ++i) {
        if (reuse_read_word(object->mark + 4u * (i + 1)) != object->identity[i])
            return false;
    }
    return reuse_samples_match(object);
}

/* The only caller must prove complete writes and drain. A reset before the last
 * store leaves magic zero even if some identity words have been written. */
static inline bool reuse_publish(const struct reuse_object *object)
{
    if (reuse_read_word(object->mark) || !reuse_samples_match(object))
        return false;
    for (unsigned i = 0; i < REUSE_WORDS - 1; ++i)
        reuse_write_word(object->mark + 4u * (i + 1), object->identity[i]);
    reuse_write_word(object->mark, REUSE_VALID);
    return true;
}

#endif

/* — t64-build (gpt-6.2-sol, medium) */
