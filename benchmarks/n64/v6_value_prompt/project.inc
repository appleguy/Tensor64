#include <stdlib.h>

/* Within one stripe, finish K group g for both prompts before g+1.
 * Each output's original four-chain merge and block recurrence is unchanged. */
static void __attribute__((noinline)) project_stripe_prompt(void)
{
    memset(output.vox, 0, sizeof output.vox);
    memset(output2.vox, 0, sizeof output2.vox);
    const uint8_t *w = current.vox;
    for (unsigned stripe = 0; stripe < ROWS; stripe += STRIPE) {
        for (unsigned g = 0; g < GROUPS; ++g) {
            const float *x0 = input.vox + g * GROUP;
            const float *x1 = input2.vox + g * GROUP;
            for (unsigned r = stripe; r < stripe + STRIPE; ++r, w += BLOCK)
                accumulate_prompt_block(w, x0, x1, &output.vox[r], &output2.vox[r]);
        }
    }
}

#ifdef N64
static const struct { char impl, arm; } cases[] = {
    {'t','i'}, {'b','i'}, {'m','i'}, {'s','i'},
    {'t','a'}, {'b','a'}, {'m','a'}, {'s','a'},
    {'s','a'}, {'m','a'}, {'b','a'}, {'t','a'},
    {'s','i'}, {'m','i'}, {'b','i'}, {'t','i'},
};
_Static_assert(sizeof cases / sizeof *cases == CASES, "complete mirrored study");
#endif

static bool paired_prompt(char impl)
{
    return impl == 'm' || impl == 's';
}

static char weight_layout(char impl)
{
    return impl == 'b' || impl == 's' ? 'b' : 'c';
}

static void (*project_for(char impl))(void)
{
    switch (impl) {
    case 't': return project_table;
    case 'b': return project_blocked;
    case 'm': return project_multi;
    case 's': return project_stripe_prompt;
    default: abort();
    }
}
