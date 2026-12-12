/* The fixture supplies a prompt, a vocabulary and the Engram rows checked
 * by decode.h. All continuations come from running the model here. */
#pragma once
#ifdef L1_STORY
typedef struct {
    uint32_t rand_state;
    unsigned id, pos;
} story_state;

static inline story_state story_begin(void) {
    return (story_state){L1_STORY, story_prompt[0], 0};
}

static inline unsigned story_step(story_state *s, const float *logits) {
    REQUIRE(s->pos < 128);
    if (++s->pos < L1_PREFIX) return s->id = story_prompt[s->pos];
    /* Strict insertion keeps the lower vocabulary ID first at equal logits.
     * The first 16 insertions grow the list without reading empty slots. */
    unsigned top[16];
    for (unsigned i=0; i<2048; ++i) {
        REQUIRE(logits[i] > -1048576.0f && logits[i] < 1048576.0f);
        unsigned j=i<16 ? i : 16;
        while (j && logits[i] > logits[top[j-1]]) {
            if (j<16) top[j]=top[j-1];
            --j;
        }
        if (j<16) top[j]=i;
    }
    int32_t best=INT32_MIN;
    uint32_t r=s->rand_state;
    for (unsigned i=0; i<16; ++i) {
        r^=r<<13; r^=r>>17; r^=r<<5;
        int32_t score=(int32_t)(logits[top[i]]*1024.0f)+story_noise[r>>21];
        if (score>best) { best=score; s->id=top[i]; }
    }
    s->rand_state=r;
    return s->id;
}
#endif
