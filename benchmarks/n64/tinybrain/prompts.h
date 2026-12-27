#ifndef TENSOR64_TINYBRAIN_PROMPTS_H
#define TENSOR64_TINYBRAIN_PROMPTS_H

/* Publisher tokenizer at 97075ade5107b384c1587ae6365dc40ecb754d72.
 * User: "Why is the sky blue?" with assistant generation prefix. */
static const int tb_prompt[] = {
    31899, 4, 25, 6939, 329, 276, 5636, 3683, 31957, 25, 7, 25, 5, 25,
};
#define TB_PROMPT_COUNT ((int)(sizeof(tb_prompt) / sizeof(tb_prompt[0])))

/* User: "Why does a bathroom mirror fog up after a hot shower?
 * Explain it to a curious child." with assistant generation prefix. */
static const int tb_mirror[] = {
    31899, 4, 25, 6939, 692, 272, 8693, 7940, 16272, 490, 789, 272, 2560,
    10450, 31957, 22081, 342, 297, 272, 7420, 1196, 31920, 25, 7, 25, 5, 25,
};
#define TB_MIRROR_COUNT ((int)(sizeof(tb_mirror) / sizeof(tb_mirror[0])))

#endif
