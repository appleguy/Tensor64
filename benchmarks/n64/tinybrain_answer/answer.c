/* One free greedy answer through the native c128 V8 decoder. */
#define _POSIX_C_SOURCE 200809L
#include "tinybrain.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#ifdef TB_N64
#include <libdragon.h>
#include <libcart/cart.h>
#include "sd_reader.h"
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "sc64aux.h"
#define emit debugf
#define tick get_ticks
#define CLOCK_HZ TICKS_PER_SECOND
#else
#include <errno.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include "sectors.h"
#define emit printf
#define CLOCK_HZ 1000000000u

static uint64_t tick(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * CLOCK_HZ + now.tv_nsec;
}
#endif

static const int prompt[] = {
    31899, 4, 25, 3276, 692, 272, 22436, 17436, 859, 276, 2529, 764,
    272, 16345, 304, 18330, 2929, 31957, 25, 7, 25, 5, 25,
};
enum {
    PROMPT_COUNT = sizeof(prompt) / sizeof(prompt[0]),
    CAPACITY = TB_CONTEXT - PROMPT_COUNT,
    PIECE_BYTES = 128, HEX_BYTES = 48, CLOCK_SAMPLES = 64
};
_Static_assert(TB_CONTEXT == 128 && TB_GGUF_BYTES == 239386336u, "native V8 c128 only");

enum stage { MOUNT, INIT, PREFILL, DECODE, PIECE, CLEANUP, STAGES };

struct measure {
    uint64_t ticks, calls, sectors, sd, errors;
};
struct choice {
    struct measure work, piece;
    int id, bytes;
    char text[PIECE_BYTES];
};

static struct measure phases[STAGES];
static struct measure *reads;
static struct choice choices[CAPACITY];
static unsigned generated;
static int release, reopen;
static bool restored = true, unsupported;
static uint64_t infer, total;

static void account(uint32_t count, uint64_t elapsed, int rc)
{
    if (reads) {
        ++reads->calls;
        reads->sd += elapsed;
        if (rc)
            ++reads->errors;
        else
            reads->sectors += count;
    }
}

#ifdef TB_N64
static bool acquired, released;
int __real_cart_card_rd_dram(void *, uint32_t, uint32_t);
int __real_cart_init(void);
int __real_cart_exit(void);

int __wrap_cart_card_rd_dram(void *dst, uint32_t lba, uint32_t count)
{
    uint64_t begin = tick();
    int rc = __real_cart_card_rd_dram(dst, lba, count);
    account(count, tick() - begin, rc);
    return rc;
}

int __wrap_cart_init(void)
{
    int rc = __real_cart_init();
    if (!rc)
        acquired = true;
    return rc;
}

int __wrap_cart_exit(void)
{
    int rc = __real_cart_exit();
    /* Retain any failing release even if the SDK calls exit again. */
    if (!released || !release)
        release = rc;
    released = true;
    return rc;
}

static int open_model(const char *unused)
{
    int rc = tb_sd_open("/T64/TB360V8.GGUF", TB_GGUF_BYTES);
    (void)unused;
    unsupported = rc && !acquired && cart_type < 0;
    return rc;
}

static void close_model(void)
{
    tb_sd_close();
    if (acquired || cart_type >= 0) {
        if (!released)
            cart_exit();
        /* Reopen the cart register interface, not the SD filesystem. */
        reopen = cart_init();
        restored = released && !release && !reopen;
    }
}
#else
static struct tb_disk disk;
static int model_fd = -1;

static int file_sectors(uint32_t lba, void *dst, uint32_t count)
{
    uint64_t begin = tick();
    uint32_t offset = lba * SECTOR_BYTES;
    size_t bytes = (size_t)count * SECTOR_BYTES;
    size_t valid = TB_GGUF_BYTES - offset;
    if (valid > bytes)
        valid = bytes;
    size_t done = 0;
    while (done < valid) {
        ssize_t got = pread(model_fd, (char *)dst + done, valid - done, offset + done);
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0) {
            account(count, tick() - begin, -1);
            return -1;
        }
        done += (size_t)got;
    }
    memset((char *)dst + valid, 0, bytes - valid); /* file's partial last sector */
    account(count, tick() - begin, 0);
    return 0;
}

static int open_model(const char *path)
{
    model_fd = open(path, O_RDONLY);
    if (model_fd < 0 || lseek(model_fd, 0, SEEK_END) != TB_GGUF_BYTES)
        return -1;
    disk.read = file_sectors;
    disk.bytes = TB_GGUF_BYTES;
    return 0;
}

static void close_model(void)
{
    if (model_fd >= 0)
        release = close(model_fd);
    restored = !release;
}
#endif

static int read_model(uint32_t offset, void *dst, size_t bytes)
{
#ifdef TB_N64
    int rc = tb_sd_read_at(offset, dst, bytes);
#else
    int rc = tb_disk_read(&disk, offset, dst, bytes);
#endif
    /* tb_init starts with a 1024-byte read at zero. Never accept the
       alternate V8S1 tag for this native-layout measurement. */
    return rc || (!offset && bytes >= 4 && memcmp(dst, "GGUF", 4) != 0) ? -1 : 0;
}

static uint64_t start(struct measure *m)
{
    reads = m;
    return tick();
}

static void finish(struct measure *m, uint64_t begin)
{
    m->ticks = tick() - begin;
    reads = NULL;
}

static void accumulate(struct measure *sum, const struct measure *item)
{
    sum->ticks += item->ticks;
    sum->calls += item->calls;
    sum->sectors += item->sectors;
    sum->sd += item->sd;
    sum->errors += item->errors;
}

static const char *answer(void)
{
    uint64_t begin = tick();
    const char *reason = "cap";
    for (unsigned i = 0; i < CAPACITY; ++i) {
        struct choice *c = &choices[i];
        uint64_t step = start(&c->work);
        if (i == 0) {
            tb_reset();
            c->id = tb_prompt_step(prompt, PROMPT_COUNT);
        } else {
            c->id = tb_step(choices[i - 1].id);
        }
        finish(&c->work, step);
        accumulate(&phases[i ? DECODE : PREFILL], &c->work);
        if (c->id < 0 || c->id >= TB_VOCAB) {
            reason = "decode";
            break;
        }
        ++generated;
        if (TB_IS_STOP(c->id)) {
            reason = "stop";
            break;
        }
        uint64_t render = start(&c->piece);
        c->bytes = tb_piece(c->id, c->text, sizeof(c->text));
        finish(&c->piece, render);
        accumulate(&phases[PIECE], &c->piece);
        if (c->bytes < 0) {
            reason = "piece";
            break;
        }
    }
    infer = tick() - begin;
    return reason;
}

static const char *run(const char *path)
{
    uint64_t begin = start(&phases[MOUNT]);
    int rc = open_model(path);
    finish(&phases[MOUNT], begin);
    const char *reason = "mount";
    if (!rc) {
        uint64_t init = start(&phases[INIT]);
        rc = tb_init(read_model);
        finish(&phases[INIT], init);
        reason = rc ? "init" : answer();
    }
    uint64_t cleanup = start(&phases[CLEANUP]);
    close_model();
    finish(&phases[CLEANUP], cleanup);
    total = tick() - begin;
    return reason;
}

#define MEASURE_FORMAT "ticks=%" PRIu64 ",calls=%" PRIu64 ",sectors=%" PRIu64 \
                       ",sd=%" PRIu64 ",errors=%" PRIu64 "\n"
#define MEASURE_ARGS(m) (m).ticks, (m).calls, (m).sectors, (m).sd, (m).errors

static bool report(const char *mode, const char *reason, unsigned memory)
{
    static const char *names[] = {"mount", "init", "prefill", "decode", "piece", "cleanup"};
    uint64_t clock_min = UINT64_MAX, clock_sum = 0, format = 0;
    for (unsigned i = 0; i < CLOCK_SAMPLES; ++i) {
        uint64_t a = tick();
        uint64_t sample = tick() - a;
        if (sample < clock_min)
            clock_min = sample;
        clock_sum += sample;
    }
    emit("TBA,BOOT,build=tbans28,memory=%u,context=%u,prompt=%u,model_bytes=%u,hz=%" PRIu64 "\n",
         memory, TB_CONTEXT, PROMPT_COUNT, TB_GGUF_BYTES, (uint64_t)CLOCK_HZ);
    char ids[PROMPT_COUNT * 6 + 1];
    size_t next = 0;
    for (unsigned i = 0; i < PROMPT_COUNT; ++i)
        next += (size_t)snprintf(ids + next, sizeof(ids) - next, "%s%d", i ? "/" : "", prompt[i]);
    emit("TBA,PROMPT,id=b18,ids=%s\n", ids);
    for (unsigned s = 0; s < STAGES; ++s)
        emit("TBA,PHASE,name=%s," MEASURE_FORMAT, names[s], MEASURE_ARGS(phases[s]));
    for (unsigned i = 0; i < generated; ++i) {
        const struct choice *c = &choices[i];
        emit("TBA,TOKEN,i=%u,id=%d," MEASURE_FORMAT, i, c->id, MEASURE_ARGS(c->work));
        emit("TBA,PIECE,i=%u,bytes=%d," MEASURE_FORMAT, i, c->bytes, MEASURE_ARGS(c->piece));
        for (int off = 0; off < c->bytes; off += HEX_BYTES) {
            static const char hex[] = "0123456789abcdef";
            char out[HEX_BYTES * 2 + 1];
            int span = c->bytes - off;
            if (span > HEX_BYTES)
                span = HEX_BYTES;
            uint64_t begin = tick();
            for (int j = 0; j < span; ++j) {
                uint8_t b = (uint8_t)c->text[off + j];
                out[j * 2] = hex[b >> 4];
                out[j * 2 + 1] = hex[b & 15];
            }
            out[span * 2] = '\0';
            __asm__ volatile ("" : : "g"(out) : "memory");
            format += tick() - begin;
            emit("TBA,DATA,i=%u,off=%d,hex=%s\n", i, off, out);
        }
    }
    emit("TBA,CLOCK,samples=%u,min=%" PRIu64 ",sum=%" PRIu64 ",format=%" PRIu64 "\n",
         CLOCK_SAMPLES, clock_min, clock_sum, format);
    bool ok = restored && (unsupported || !strcmp(reason, "stop") || !strcmp(reason, "cap"));
    emit("TBA,END,mode=%s,reason=%s,generated=%u,positions=%u,infer=%" PRIu64
         ",total=%" PRIu64 ",release=%d,reopen=%d,restored=%d,ok=%d\n",
         mode, reason, generated, PROMPT_COUNT + generated,
         infer, total, release, reopen, restored, ok);
    return ok;
}

#ifdef TB_N64
int main(void)
{
    t64_crash_recovery_install();
    debug_init(DEBUG_FEATURE_LOG_EMU | DEBUG_FEATURE_LOG_USB);
    t64_status_init("tinybrain_answer", "tbans28");
    t64_status_data status = {.phase = "RUN", .prompts = PROMPT_COUNT, .tokens = CAPACITY};
    t64_status_update(&status);
    unsigned memory = get_memory_size();
    const char *reason = memory == 8u * 1024u * 1024u ? run(NULL) : "memory";
    bool ok = report(unsupported ? "unsupported" : "sd", reason, memory);
    status.phase = ok ? "DONE" : "FAILED";
    status.reason = unsupported ? "NO CART" : reason;
    status.token = generated;
    status.total_ticks = infer;
    status.verification = ok && !unsupported ? "NATIVE V8" : NULL;
    t64_status_update(&status);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
#else
int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    return report("host", run(argv[1]), 0) ? 0 : 1;
}
#endif
