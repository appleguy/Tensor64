/* The on-screen keyboard of "Ask a question" (demo.c, -DN1_ASK). The caller gives clear(), put(row, column, colour, text), the colours and the
 * K_ button bits; nothing here touches the console, so the same code runs on a PC (host_kbd.c). */
#define N1_ASK_MAX 80
typedef struct { char s[N1_ASK_MAX + 1]; int len, r, c, up; } n1_kbd;     /* up: the next letter is a capital */
static const char n1_kbd_keys[4][11] = { "abcdefghij", "klmnopqrst", "uvwxyz'-? ", "1234567890" };
/* 0: go on typing, 1: ask what is in s, -1: back to the menu */
static int n1_kbd_key(n1_kbd *k, uint32_t p) {
    if (p & K_UP) k->r = (k->r + 3) & 3;
    if (p & K_DOWN) k->r = (k->r + 1) & 3;
    if (p & K_LEFT) k->c = (k->c + 9) % 10;
    if (p & K_RIGHT) k->c = (k->c + 1) % 10;
    if (p & K_SHIFT) k->up = !k->up;
    if (p & K_BACK) { if (!k->len) return -1; k->s[--k->len] = 0; }
    if (p & K_START) { while (k->len && k->s[k->len - 1] == ' ') k->s[--k->len] = 0; return k->len > 0; }
    if ((p & K_GO) && k->len < N1_ASK_MAX) { char ch = n1_kbd_keys[k->r][k->c];
        if (ch == ' ' && !k->len) return 0;
        if (ch >= 'a' && ch <= 'z' && (k->up || !k->len)) ch -= 32;          /* the first letter is a capital by itself */
        k->s[k->len++] = ch; k->s[k->len] = 0; k->up = 0; }
    return 0;
}
static void n1_kbd_draw(const n1_kbd *k) {
    char b[36]; clear(); put(0, 0, GOLD, "TENSOR64"); put(0, 10, DIM, "Ask a question");
    int row = 3, col = 1;                                                   /* up to 33 a line, broken at a space where there is one */
    for (int at = 0; at < k->len; ) {
        int m = k->len - at;
        if (m > 33) for (m = 33; m && k->s[at + m] != ' '; m--) {}
        if (!m) m = 33;
        snprintf(b, sizeof b, "%.*s", m, k->s + at); put(row, 1, WHITE, b); col = 1 + m; at += m;
        if (at < k->len) { row++; col = 1; if (k->s[at] == ' ') at++; }
    }
    if (col > 33) { row++; col = 1; }
    put(row, col, GOLD, "_");
    snprintf(b, sizeof b, "%2d/%d", k->len, N1_ASK_MAX); put(0, 29, DIM, b);
    for (int r = 0; r < 4; r++) for (int c = 0; c < 10; c++) { char ch = n1_kbd_keys[r][c]; if ((k->up || !k->len) && ch >= 'a' && ch <= 'z') ch -= 32;
        int on = r == k->r && c == k->c; char s[4] = { on ? '[' : ' ', ch == ' ' ? '_' : ch, on ? ']' : ' ', 0 }; put(9 + 2 * r, 2 + 3 * c, on ? GOLD : WHITE, s); }
    put(18, 0, DIM, "A: type  B: delete  Z: capital"); put(19, 0, DIM, "Start: ask  B on empty: back"); put(20, 0, DIM, "_ is a space");
}
#ifdef SELFTEST
/* presses the buttons that type s on an empty keyboard; 0 if s has a character the keyboard does not */
static int n1_kbd_type(n1_kbd *k, const char *s) {
    memset(k, 0, sizeof *k);
    for (; *s; s++) { char ch = *s; int upper = ch >= 'A' && ch <= 'Z', r, c; if (upper) ch += 32; else if (!k->len && ch >= 'a' && ch <= 'z') return 0;
        for (r = 0; r < 4; r++) { const char *f = memchr(n1_kbd_keys[r], ch, 10); if (f) { c = f - n1_kbd_keys[r]; break; } }
        if (r == 4) return 0;
        while (k->r != r) n1_kbd_key(k, K_DOWN);
        while (k->c != c) n1_kbd_key(k, K_RIGHT);
        if (upper && k->len) n1_kbd_key(k, K_SHIFT);
        int n = k->len; n1_kbd_key(k, K_GO); if (k->len != n + 1) return 0; }
    return 1;
}
#endif
