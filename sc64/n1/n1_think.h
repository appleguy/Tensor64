/* n1_think.h: visible thinking, used by demo.c, host_sample.c and host_state.c. Off unless -DN1_THINK.
 * Reference: tensor64-astra's thinking/protocol.py (cases.json 4b34533788b8), tokenizer 7f2324a9.
 * "Question: q\nAnswer:" is asked as "Question: q\nThink:" when that, a card's pieces included, is at most 48 pieces. A thought is at most 30
 * pieces; a piece with a newline, or the end token, ends it and is dropped; a 30th piece stays. "\nAnswer:" is then fed once, the repetition
 * penalty starts afresh, and the answer is at most 40 pieces, ended the same way (the delimiter is neither shown nor fed; astra, 12-22, on top of
 * cases.json, where only the end token ends an answer). A longer question is answered directly, under the same answer limits. */
#ifndef N1_THINK_H
#define N1_THINK_H
static const uint16_t n1_think_cue[4] = { 199, 960, 783, 26 }, n1_answer_cue[5] = { 199, 1788, 987, 264, 26 };   /* "\nThink:", "\nAnswer:" */
static const uint16_t n1_newlines[6] = { 199, 202, 649, 1319, 1936, 1990 };                                    /* every piece with \r or \n */
enum { N1_THOUGHT_MAX = 30, N1_ANSWER_MAX = 40, N1_THINK_PROMPT = 48 };
enum { N1_NOTHINK, N1_THOUGHT, N1_CUE, N1_ANSWER, N1_OVER };
typedef struct { int phase, made, k, nq; uint16_t q[6]; } n1_think;
/* ids: a question prompt of n pieces ending "\nAnswer:" -> out, ending "\nThink:". Returns the new count, or 0: answer directly */
static int n1_think_prompt(const uint16_t *ids, int n, uint16_t *out) {
    if (n < 5 || n - 1 > N1_THINK_PROMPT || memcmp(ids + n - 5, n1_answer_cue, sizeof n1_answer_cue)) return 0;
    memcpy(out, ids, 2 * (n - 5)); memcpy(out + n - 5, n1_think_cue, sizeof n1_think_cue); return n - 1;
}
/* t: the piece just sampled, phase N1_THOUGHT or N1_ANSWER. 1 = a piece of the thought or answer, to show. The phase becomes N1_CUE when the
 * thought is over (feed n1_think_next until n1_think_cued says 0) and N1_OVER when the answer is */
static int n1_think_take(n1_think *h, int t) {
    int end = !t; for (int i = 0; i < 6; i++) end |= t == n1_newlines[i];
    if (h->phase == N1_THOUGHT) {
        if (!end && ++h->made < N1_THOUGHT_MAX) return 1;
        h->k = h->nq = 0; if (!end) h->q[h->nq++] = t;
        for (int i = 0; i < 5; i++) h->q[h->nq++] = n1_answer_cue[i];
        h->phase = N1_CUE; return !end;
    }
    if (end) { h->phase = N1_OVER; return 0; }
    if (++h->made == N1_ANSWER_MAX) h->phase = N1_OVER;
    return 1;
}
static int n1_think_next(n1_think *h) { return h->q[h->k++]; }          /* the piece to feed, phase N1_CUE */
/* after that step: 1 = more of the cue to come, nothing to sample; 0 = the answer starts, sample it from this step */
static int n1_think_cued(n1_think *h) { if (h->k < h->nq) return 1; h->phase = N1_ANSWER; h->made = 0; return 0; }
#endif
