// Exact CPU cache replay of a recorded line tape at any addresses. See line_tape.py for the tape's words.
// usage: line_tape TAPE [MAP]   MAP rows: old_first old_end new_first (hex physical bytes)
// prints one JSON object: per marker and class (work, wait, interrupt) the refills by who else was busy, and the worst pairs.
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
enum { CODE = 1 << 18, DATA = 1 << 19, KINDS = 4, PARTS = 256 };
static uint32_t code_at[CODE], data_at[DATA], code_tag[512], code_old[512], data_tag[512], data_old[512];
static uint8_t dirty[512];
typedef struct { uint64_t i[3][KINDS], d[3][KINDS], wb[3][KINDS], lines[3], reads[3], writes[3], wait_turns, wait_events, t0, t1; } Part;
static Part part[PARTS];
typedef struct { uint64_t key; uint64_t n; } Pair;
static Pair pairs[2][1 << 20];
static void clash(int data, uint32_t in, uint32_t out) {
    uint64_t key = ((uint64_t)in << 32 | out) + 1, h = key * 0x9e3779b97f4a7c15ull >> 44;
    while (pairs[data][h].key && pairs[data][h].key != key) h = (h + 1) & ((1 << 20) - 1);
    pairs[data][h].key = key; pairs[data][h].n++;
}
static int by_count(const void *a, const void *b) { uint64_t x = ((Pair *)a)->n, y = ((Pair *)b)->n; return x < y ? 1 : x > y ? -1 : 0; }
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    int fd = open(argv[1], O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { perror(argv[1]); return 2; }
    size_t n = st.st_size / 4; const uint32_t *w = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    uint8_t *idle = calloc(n + 1, 1);
    for (uint32_t k = 0; k < CODE; k++) code_at[k] = k;
    for (uint32_t k = 0; k < DATA; k++) data_at[k] = k;
    if (argc > 2) {
        FILE *f = fopen(argv[2], "r"); uint32_t a, b, c; if (!f) { perror(argv[2]); return 2; }
        while (fscanf(f, "%x %x %x", &a, &b, &c) == 3) {
            for (uint32_t k = (a + 31) >> 5; k << 5 < b && k < CODE; k++) code_at[k] = ((k << 5) - a + c) >> 5;
            for (uint32_t k = (a + 15) >> 4; k << 4 < b && k < DATA; k++) data_at[k] = ((k << 4) - a + c) >> 4;
        }
        fclose(f);
    }
    for (size_t k = 0; k < n; k++) {
        if (w[k] >> 30 != 3) continue;
        uint32_t kind = w[k] >> 27 & 7, v = w[k] & 0x7ffffff;
        if (kind == 0 && v <= k) memset(idle + k - v, 1, v);
        if (kind == 3) k++;
    }
    memset(code_tag, 255, sizeof code_tag); memset(data_tag, 255, sizeof data_tag);
    int at = 0; Part *p = &part[0];
    for (size_t k = 0; k < n; k++) {
        uint32_t e = w[k], type = e >> 30;
        if (type == 3) {
            uint32_t kind = e >> 27 & 7, v = e & 0x7ffffff;
            if (kind == 0) { p->wait_turns++; p->wait_events += v; }
            else if (kind == 1) { if (!p->t0) p->t0 = v; p->t1 = v; }
            else if (kind == 2) { if (at + 1 < PARTS) p = &part[++at]; }
            else if (kind == 3 && k + 1 < n) {
                uint32_t op = w[++k] >> 27, line = w[k] & 0x7ffff;
                if (!(op & 1)) {
                    uint32_t to = code_at[line >> 1], s = to & 511;
                    if (op == 0x10 ? code_tag[s] == to : op == 0) code_tag[s] = ~0u;
                } else {
                    uint32_t to = op & 0x10 ? data_at[line] : line, s = to & 511; int hit = op & 0x10 ? data_tag[s] == to : 1;
                    if (op == 0x0d) { s = data_at[line] & 511; data_tag[s] = data_at[line]; data_old[s] = line; dirty[s] = 1; }
                    else if (hit && (op == 0x15 || op == 0x01)) { data_tag[s] = ~0u; dirty[s] = 0; }
                    else if (hit && op == 0x11) { data_tag[s] = ~0u; dirty[s] = 0; }
                    else if (hit && op == 0x19) dirty[s] = 0;
                }
            }
            continue;
        }
        int who = idle[k] ? 1 : e >> 27 & 1 ? 2 : 0, busy = e >> 28 & 3; // 0 alone, 1 RSP copy, 2 PI, 3 both
        uint32_t line = e & 0x7ffff;
        if (type == 0) {
            uint32_t to = code_at[line], s = to & 511; p->lines[who]++;
            if (code_tag[s] != to) { p->i[who][busy]++; if (who != 1 && code_tag[s] != ~0u) clash(0, line, code_old[s]); code_tag[s] = to; code_old[s] = line; }
        } else {
            uint32_t to = data_at[line], s = to & 511; (type == 1 ? p->reads : p->writes)[who]++;
            if (data_tag[s] != to) {
                p->d[who][busy]++; if (dirty[s]) p->wb[who][busy]++;
                if (who != 1 && data_tag[s] != ~0u) clash(1, line, data_old[s]);
                data_tag[s] = to; data_old[s] = line; dirty[s] = 0;
            }
            if (type == 2) dirty[s] = 1;
        }
    }
    printf("{\"events\":%zu,\"parts\":[", n);
    for (int k = 0; k <= at; k++) {
        p = &part[k]; printf("%s{\"ms\":%.3f,\"wait_turns\":%llu,\"wait_events\":%llu", k ? "," : "", (p->t1 - p->t0) * 1024 / 46875., (unsigned long long)p->wait_turns, (unsigned long long)p->wait_events);
        const char *name[3] = {"work", "wait", "interrupt"};
        for (int c = 0; c < 3; c++) {
            printf(",\"%s\":{\"lines\":%llu,\"reads\":%llu,\"writes\":%llu", name[c], (unsigned long long)p->lines[c], (unsigned long long)p->reads[c], (unsigned long long)p->writes[c]);
            uint64_t (*t[3])[KINDS] = {p->i, p->d, p->wb}; const char *tn[3] = {"code", "data", "writeback"};
            for (int q = 0; q < 3; q++) printf(",\"%s\":[%llu,%llu,%llu,%llu]", tn[q], (unsigned long long)t[q][c][0], (unsigned long long)t[q][c][1], (unsigned long long)t[q][c][2], (unsigned long long)t[q][c][3]);
            printf("}");
        }
        printf("}");
    }
    printf("]");
    for (int q = 0; q < 2; q++) {
        qsort(pairs[q], 1 << 20, sizeof(Pair), by_count); printf(",\"%s_pairs\":[", q ? "data" : "code");
        for (int k = 0; k < 400 && pairs[q][k].n; k++) { uint64_t key = pairs[q][k].key - 1; printf("%s[%u,%u,%llu]", k ? "," : "", (unsigned)(key >> 32), (unsigned)key, (unsigned long long)pairs[q][k].n); }
        printf("]");
    }
    puts("}"); return 0;
}
