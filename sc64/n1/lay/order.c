/* order i|d UNITS OUT SECONDS THREADS SEED TRACE...   Order the .text or .bss input sections so a direct-mapped cache misses least.
 * Only the order changes and the section may not end later than it does now, so no RAM is added and nothing behind it moves. Score = 48 x code misses, or 40 x (data misses + write-backs), by exact
 * replay of every traced access (ares costs). Annealing over permutations, one chain per thread, best chain wins.
 * UNITS (from secs.py) maps every section of the traced program to the program being laid out; they may be the same program.
 * Trace record, 32 bytes: kind, size, flags, physical address, virtual address, pc, cycle. Tensor64-fpga, after tensor64-planner's cplace.c. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
typedef struct { uint8_t k, sz; uint16_t fl; uint32_t pa; uint64_t va, pc, cy; } R;
typedef struct { uint32_t a, n, al, ta, tn; char s[160]; } S; typedef struct { uint32_t ta, tn, a, n; int u; } M;          /* target address, size, alignment; trace address, size */
static M mp[4000]; static int nm; static uint32_t hp0, hp1;
static int mcmp(const void *a, const void *b) { uint32_t x = ((M *)a)->ta, y = ((M *)b)->ta; return x < y ? -1 : x > y; }
enum { MAXU = 500 }; static int slackw = 1; static double critms, allms;          /* cost of a miss off the critical path, in eighths */
static S u[MAXU]; static int nu, D, sh, nfix; static uint32_t base, lim, *ev; static size_t ne, cap; static double secs; static int seed;
static int cmp(const void *a, const void *b) { uint32_t x = ((S *)a)->a, y = ((S *)b)->a; return x < y ? -1 : x > y; }
static void push(uint32_t e) { static uint32_t last = ~0u; if (e == last && e >> 29 < 2) return; last = e; if (ne == cap) ev = realloc(ev, 4 * (cap = cap ? 2 * cap : 1 << 22)); ev[ne++] = e; }
/* event: type 3 bits | on the critical path 1 | unit 9 | line in unit 19 */
enum { RD, WR, CLAIM, INV, WB, WBINV, EMPTY = 7 };          /* CLAIM: create dirty exclusive, no memory read */
static uint64_t run(const uint32_t *of, uint64_t *mo, uint64_t *wo) {
    uint32_t tag[512]; uint8_t dirty[512]; memset(tag, 255, sizeof tag); memset(dirty, 0, sizeof dirty); uint64_t mw[4] = { 0 };
    for (size_t i = 0; i < ne; i++) { uint32_t e = ev[i], y = e >> 29, k = e >> 28 & 1, g = (e & 0x7ffff) + of[e >> 19 & 511], s = g & 511;
        if (y <= CLAIM) { if (tag[s] != g) { mw[k] += y != CLAIM; mw[2 + k] += dirty[s]; tag[s] = g; dirty[s] = 0; } dirty[s] |= y != RD; }
        else if (y == EMPTY) { for (int j = 0; j < 512; j++) mw[2 + k] += dirty[j]; memset(tag, 255, sizeof tag); memset(dirty, 0, sizeof dirty); }
        else if (tag[s] == g) { if (y != INV) mw[2 + k] += dirty[s]; if (y != WB) tag[s] = ~0u; dirty[s] = 0; } }
    if (mo) *mo = mw[0] + mw[1]; if (wo) *wo = mw[2] + mw[3]; int C = D ? 40 : 48; critms = C * (mw[1] + mw[3]) / 93750.; allms = C * (mw[0] + mw[1] + mw[2] + mw[3]) / 93750.;
    return C * (8 * (mw[1] + mw[3]) + slackw * (mw[0] + mw[2])); }
/* Which records can delay the token? A wait is a small loop that writes nothing and reads at most four fixed addresses, for 150 cycles or more. CPU work between the launch of an
 * RSP job and a wait that follows it only shortens that wait, so it is off the path. Everything else is on it. Marks are ranges of record numbers. */
static size_t (*off)[2], noff; static uint32_t launch; static double waited;
static void ranges(FILE *f) { static R b[65536]; size_t n, at = 0, L = 0, w0 = 0; uint32_t lo = 0, hi = 0, dl[4] = { 0 }; int nd = 0; uint64_t c0 = 0, cl = 0; static size_t capo; noff = 0;
    while ((n = fread(b, 32, 65536, f))) for (size_t i = 0; i < n; i++, at++) { R *r = b + i; if (r->pa == launch && r->k < 2) { L = at; }
        int brk = 0; if (r->k < 2) { uint32_t l2 = r->pa < lo ? r->pa : lo, h2 = r->pa > hi ? r->pa : hi; if (h2 - l2 >= 96) brk = 1; else lo = l2, hi = h2; }
        else if (r->k < 6) { uint32_t l = r->pa; int k = 0; while (k < nd && dl[k] != l) k++; if (k == nd) { if (nd == 4) brk = 1; else dl[nd++] = l; } if (r->k > 3) brk = 1; } else if (r->k == 8) brk = 1;
        if (r->cy - cl > 100000 || r->cy < cl) { brk = 1; L = w0 = at; c0 = cl; }          /* next traced token */
        if (brk) { if (cl - c0 >= 150 && L < w0) { if (noff == capo) off = realloc(off, sizeof *off * (capo = capo ? 2 * capo : 4096)); if (noff && off[noff - 1][1] > L) off[noff - 1][1] = at; else { off[noff][0] = L; off[noff++][1] = at; } waited += cl - c0; if (getenv("WAITS")) fprintf(stderr, "%x %llu\n", lo, (unsigned long long)(cl - c0)); }
            c0 = r->cy; w0 = at; lo = hi = r->k < 2 ? r->pa : lo; if (r->k >= 2) { lo = ~0u >> 1; hi = 0; } nd = 0; }
        cl = r->cy; } rewind(f); }
static uint32_t place(const int *p, uint32_t *of) { uint32_t a = base; of[0] = 0; for (int i = 0; i < nu; i++) { S *q = u + p[i]; a = (a + q->al - 1) & -q->al; if (i < nfix) a = q->a; of[p[i] + 1] = a >> sh; a += q->n; } return a; }
/* who misses: per unit, in this cache and in a fully associative one of the same size (what no placement can fix) */
static void who(const uint32_t *of, int nt) { static uint64_t c[MAXU + 256][2]; memset(c, 0, sizeof c); uint32_t tag[512], fa[512]; static uint32_t stamp[1 << 19]; uint64_t st[512]; memset(tag, 255, sizeof tag); memset(fa, 255, sizeof fa); memset(st, 0, sizeof st);
    static short at[1 << 19]; memset(at, 255, sizeof at); (void)stamp;
    for (size_t i = 0; i < ne; i++) { uint32_t e = ev[i], y = e >> 29, o = e >> 19 & 511, g = ((e & 0x7ffff) + of[o]) & 0x7ffff, s = g & 511; int b = o ? o : MAXU + (g >> (19 - 8));
        if (y == EMPTY) { memset(tag, 255, sizeof tag); memset(at, 255, sizeof at); memset(fa, 255, sizeof fa); memset(st, 0, sizeof st); continue; }
        if (y > CLAIM) { if (y != WB) { if (tag[s] == g) tag[s] = ~0u; if (at[g] >= 0) { st[at[g]] = 0; fa[at[g]] = ~0u; at[g] = -1; } } continue; }
        if (tag[s] != g) { tag[s] = g; c[b][0] += y != CLAIM; }
        if (at[g] < 0) { int v = 0; for (int j = 1; j < 512; j++) if (st[j] < st[v]) v = j; if (fa[v] != ~0u) at[fa[v]] = -1; fa[v] = g; at[g] = v; c[b][1] += y != CLAIM; } st[at[g]] = i + 1; }
    uint64_t a = 0, z = 0; for (int i = 0; i < MAXU + 256; i++) a += c[i][0], z += c[i][1]; printf("per token: %llu misses, %llu in a fully associative cache\n", a / nt, z / nt);
    for (int k = 0; k < 24; k++) { int m = 0; for (int i = 0; i < MAXU + 256; i++) if (c[i][0] > c[m][0]) m = i; if (!c[m][0]) break; char t[64]; if (m >= MAXU) sprintf(t, "address %06x", (m - MAXU) << (11 + sh)); printf("%8llu %8llu  %s\n", c[m][0] / nt, c[m][1] / nt, m >= MAXU ? t : u[m - 1].s); c[m][0] = 0; } }
/* units smaller than a line can start inside one: keep the original offset within the line for code, start data on a line */
static int hot[MAXU], nh; typedef struct { int p[MAXU]; uint64_t s; uint64_t r; long n; } T;
static uint64_t rnd(T *t) { t->r ^= t->r << 13; t->r ^= t->r >> 7; t->r ^= t->r << 17; return t->r; }
static void move(int *p, int a, int b) { int x = p[a]; if (a < b) memmove(p + a, p + a + 1, (b - a) * sizeof *p); else memmove(p + b + 1, p + b, (a - b) * sizeof *p); p[b] = x; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void *chain(void *x) { T *t = x; uint32_t of[MAXU + 1]; int cur[MAXU], q[MAXU]; memcpy(cur, t->p, sizeof cur); place(cur, of); uint64_t c = run(of, 0, 0); t->s = c; double t0 = now(), T0 = c * 0.004, f;
    while ((f = (now() - t0) / secs) < 1) { memcpy(q, cur, sizeof q); int k = rnd(t) % 10, a = nfix + rnd(t) % (nu - nfix), b = nfix + rnd(t) % (nu - nfix);
        if (rnd(t) % 4) { int h = hot[rnd(t) % nh]; for (a = nfix; q[a] != h; a++) {} }
        if (k < 5) move(q, a, b); else if (k < 9) { int z = q[a]; q[a] = q[b]; q[b] = z; } else { int l = 1 + rnd(t) % 6; for (int i = 0; i < l && a + i < nu && b + i < nu; i++) { int z = q[a + i]; q[a + i] = q[b + i]; q[b + i] = z; } }
        if (place(q, of) > lim) continue;
        uint64_t s = run(of, 0, 0); t->n++; double T = T0 * pow(1e-3, f);
        if (s <= c || exp(((double)c - (double)s) / T) > (rnd(t) >> 11) / 9007199254740992.) { memcpy(cur, q, sizeof q); c = s; if (s < t->s) { t->s = s; memcpy(t->p, q, sizeof q); } } }
    return 0; }
int main(int c, char **v) { D = v[1][0] == 'd'; if (getenv("SLACKW")) slackw = atoi(getenv("SLACKW")); if (getenv("LAUNCH")) launch = strtoul(getenv("LAUNCH"), 0, 16) & 0x1fffffff; sh = D ? 4 : 5; secs = atof(v[4]); int th = atoi(v[5]); seed = atoi(v[6]); char ty[8]; FILE *f = fopen(v[2], "r");
    { uint32_t ta, tn, a, n, al; char nam[160]; while (fscanf(f, "%x %x %x %x %u %7s %159s", &ta, &tn, &a, &n, &al, ty, nam) == 7) {
        if (*ty == 'h') { hp0 = ta; hp1 = a; continue; } if (tn) mp[nm++] = (M){ ta, tn, a, n, 0 }; if (*ty != (D ? 'b' : 't')) continue;
        S *q = u + nu++; if (nu == MAXU) return puts("too many units"), 1; q->a = a; q->n = n; q->al = al; q->ta = ta; q->tn = tn; strcpy(q->s, nam); } }
    fclose(f); qsort(u, nu, sizeof(S), cmp); qsort(mp, nm, sizeof(M), mcmp);
    /* .init and .fini are pieces of one function that fall through: keep them joined, in place in the order */
    if (!D) { int j = 0, k = -1; for (int i = 0; i < nu; i++) { char *z = strchr(u[i].s, '|') + 1; if (!strcmp(z, ".init") || !strcmp(z, ".fini")) { if (k < 0) { k = j; u[j] = u[i]; u[k].al = 32; strcpy(u[j++].s, "crt|.init+.fini"); } else u[k].n = u[i].a + u[i].n - u[k].a; } else u[j++] = u[i]; } nu = j; }
    for (int i = 0; i < nm; i++) for (int j = 0; j < nu; j++) if (mp[i].a >= u[j].a && mp[i].a < u[j].a + u[j].n) mp[i].u = j + 1;
    base = u[0].a; for (int i = 0; i < nu; i++) { if (D && u[i].al < 16) u[i].al = 16; if (D) u[i].n = (u[i].n + 15) & ~15u; if (strstr(u[i].s, ".boot") && !D) nfix = i + 1; }
    if (D) base = (base + 15) & ~15u; uint64_t acc[MAXU] = { 0 };
    for (int a = 7; a < c; a++) { f = fopen(v[a], "rb"); if (!f) return printf("no %s\n", v[a]), 1; static R b[65536]; size_t n, at = 0, ri = 0; int lo = 0; ranges(f);
        while ((n = fread(b, 32, 65536, f))) for (size_t i = 0; i < n; i++, at++) { R *r = b + i; int y; while (ri < noff && off[ri][1] <= at) ri++; uint32_t cr = (ri == noff || at < off[ri][0]) << 28;
            if (!D) { if (r->k > 1) continue; y = RD; } else if (r->k >= 2 && r->k <= 5) y = r->k >= 4 ? WR : RD;
            else if (r->k == 8 && (r->sz & 3) == 1) { if (r->sz == 0x01) { if ((r->va >> 4 & 511) == 511) push((uint32_t)EMPTY << 29 | cr); continue; }      /* index write-back: the program always walks the whole cache */
                y = r->sz == 0x0d ? CLAIM : r->sz == 0x11 ? INV : r->sz == 0x15 ? WBINV : r->sz == 0x19 ? WB : -1; if (y < 0) continue; }
            else continue;
            uint32_t pa = r->pa, l, o = 0; if (pa >= 1u << 23) continue;
            if (!(lo && pa >= mp[lo - 1].ta && pa < mp[lo - 1].ta + mp[lo - 1].tn)) { int x = 0, h = nm; while (x < h) { int m = (x + h) / 2; if (mp[m].ta <= pa) x = m + 1; else h = m; } lo = x && pa < mp[x - 1].ta + mp[x - 1].tn ? x : 0; }
            if (lo) { M *q = mp + lo - 1; uint32_t at = pa - q->ta; if (at >= q->n) at = q->n - 1; pa = q->a + at; o = q->u; l = pa >> sh; if (o) { l -= u[o - 1].a >> sh; acc[o - 1]++; } }
            else l = (pa >= hp0 && pa < 0x7F0000 ? pa + ((hp1 + 15) & ~15u) - ((hp0 + 15) & ~15u) : pa) >> sh;
            uint32_t e = l | o << 19 | (uint32_t)y << 29 | cr;
            push(e); } fclose(f); push((uint32_t)EMPTY << 29); }
    T *t = calloc(th, sizeof *t); uint32_t of[MAXU + 1]; of[0] = 0; for (int i = 0; i < nu; i++) of[i + 1] = u[i].a >> sh; uint64_t m, w, s = run(of, &m, &w);
    printf("%c: %d units, %zu events. as linked: %llu misses %llu write-backs, %.2f ms, %.2f on the critical path (waits %.0f ms)\n", *v[1], nu, ne, m, w, allms, critms, waited / 93750);
    for (int i = 0; i < nu; i++) if (acc[i] && i >= nfix) hot[nh++] = i; int id[MAXU]; for (int i = 0; i < nu; i++) id[i] = i;
    uint32_t e0 = place(id, of); lim = (e0 + 15) & ~15u; s = run(of, &m, &w); printf("same order, my alignment: %llu misses %llu write-backs, %.2f ms, %.2f critical, end %x (linked end %x), %d hot\n", m, w, allms, critms, e0, u[nu - 1].a + u[nu - 1].n, nh); fflush(stdout);
    pthread_t p[64]; for (int i = 0; i < th; i++) { memcpy(t[i].p, id, sizeof id); t[i].r = 88172645463325252ull * (2 * (seed * 64 + i) + 1); if (seed == 0 && i == 0) t[i].r = 1; pthread_create(p + i, 0, chain, t + i); }
    int best = 0; long tot = 0; for (int i = 0; i < th; i++) { pthread_join(p[i], 0); tot += t[i].n; printf(" %.2f", t[i].s / 750000.); if (t[i].s < t[best].s) best = i; }
    uint32_t e1 = place(t[best].p, of); s = run(of, &m, &w); printf("\n%ld layouts tried. best: %llu misses %llu write-backs, %.2f ms, %.2f critical, end %x\n", tot, m, w, allms, critms, e1);
    if (getenv("WHO")) who(of, atoi(getenv("WHO")));
    f = fopen(v[3], "w"); uint32_t a = base; for (int i = 0; i < nu; i++) { S *q = u + t[best].p[i]; a = (a + q->al - 1) & -q->al; if (i < nfix) a = q->a; fprintf(f, "%x %x %s %llu\n", a, q->n, q->s, acc[t[best].p[i]]); a += q->n; } fclose(f); }
