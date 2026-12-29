/* Original Q8 host session. Native computation consumes each completed read. */
/* Q8_SESSION_ACTIONS */

struct q8_batch {
    const struct jg_action *actions;
    size_t length;
};

static const struct q8_batch q8_batches[2][2] = {
    {{q8_1_1, Q8_LENGTH(q8_1_1)}, {q8_1_2, Q8_LENGTH(q8_1_2)}},
    {{q8_2_1, Q8_LENGTH(q8_2_1)}, {q8_2_2, Q8_LENGTH(q8_2_2)}},
};

struct q8_receipt {
    struct q8_read read;
    unsigned count, actions, uses, releases, second;
    size_t sd_bytes, file_bytes, pi_bytes, use_bytes;
    char trace[2 * 6 * 4 + 1];
};

struct q8_totals {
    unsigned reads, uses, releases, second;
    uint64_t logical, sd_bytes, file_bytes, pi_bytes, use_bytes;
};

static struct q8_totals q8_totals;
static unsigned q8_session_rams;
static bool q8_open;
static unsigned char q8_oracle[sizeof buffer];
_Static_assert(sizeof buffer + Q8_SECTOR - 1 <= 2 * Q8_HOME, "native read fits two fragments");
_Static_assert(Q8_SECTOR == 512 && Q8_HOME == 65536 && Q8_REQUESTS == 2,
               "generated action grant geometry");

static int q8_file(uint32_t offset, void *dst, size_t bytes)
{
    return fseek(q8_model, offset, SEEK_SET) || fread(dst, 1, bytes, q8_model) != bytes ? -1 : 0;
}

static int q8_direct_session(uint32_t offset, void *dst, size_t bytes)
{
    if (!bytes) return 0;
    if (q8_file(offset, dst, bytes)) return -1;
    ++q8_totals.reads;
    q8_totals.logical += bytes;
    printf("READ,%u,%zu\n", offset, bytes);
    return 0;
}

static int q8_observe(void *opaque, const struct jg_action *a)
{
    struct q8_receipt *receipt = opaque;
    struct q8_read *read = &receipt->read;
    if (a->opcode < JG_SD_ISSUE || a->opcode > JG_RELEASE ||
        receipt->actions >= (sizeof receipt->trace - 1) / 4)
        return JG_BAD;
    int result = q8_cb(read, a);
    if (result != JG_DONE) return result;
    const struct q8_request *request = &read->fragments[a->request];
    switch (a->opcode) {
    case JG_SD_ISSUE: {
        size_t available = TB_GGUF_BYTES - request->file;
        receipt->sd_bytes += request->padded;
        receipt->file_bytes += available < request->padded ? available : request->padded;
        break;
    }
    case JG_PI_ISSUE:
        receipt->pi_bytes += request->padded;
        receipt->second += a->ram == 1;
        break;
    case JG_USE:
        ++receipt->uses;
        receipt->use_bytes += request->bytes;
        break;
    case JG_RELEASE:
        ++receipt->releases;
        break;
    default:
        break;
    }
    char *trace = receipt->trace + 4 * receipt->actions++;
    trace[0] = '0' + a->opcode;
    trace[1] = '0' + a->request;
    trace[2] = '0' + a->cart;
    trace[3] = '0' + a->ram;
    return JG_DONE;
}

static int q8_bind_read(struct q8_receipt *receipt, uint32_t offset, void *dst,
                        size_t bytes, unsigned rams)
{
    struct q8_read *read = &receipt->read;
    if (!bytes || bytes > sizeof buffer || offset >= TB_GGUF_BYTES ||
        bytes > TB_GGUF_BYTES - offset || !rams || rams > 2)
        return JG_BAD;
    read->out = dst;
    while (bytes) {
        unsigned i = receipt->count;
        if (i >= Q8_REQUESTS) return JG_BAD;
        size_t part = Q8_HOME - offset % Q8_SECTOR;
        if (part > bytes) part = bytes;
        read->fragments[i] = q8_fragment(offset, part);
        read->cart_offset[i] = i * Q8_HOME;
        offset += part;
        bytes -= part;
        ++receipt->count;
    }
    jg_init(&read->cursor, receipt->count, read->cart, receipt->count, read->ram, rams);
    return jg_enable_rolling_sd(&read->cursor, receipt->count) ? JG_DONE : JG_BAD;
}

static int q8_guest_read(uint32_t offset, void *dst, size_t bytes)
{
    if (!bytes) return 0;
    struct q8_receipt receipt = {0};
    if (q8_open || q8_bind_read(&receipt, offset, dst, bytes, q8_session_rams) != JG_DONE)
        return -1;
    const struct q8_batch *batch = &q8_batches[q8_session_rams-1][receipt.count-1];
    struct q8_read *read = &receipt.read;
    q8_open = true;
    if (jg_run(&read->cursor, batch->actions, batch->length, q8_observe, &receipt) != JG_DONE ||
        read->held || read->pwd0 || read->cursor.posted_sd ||
        read->out != (unsigned char *)dst + bytes ||
        receipt.uses != receipt.count || receipt.releases != receipt.count)
        return -1;
    q8_open = false;
    // Oracle reads are validation I/O and are excluded from guest traffic.
    if (q8_file(offset, q8_oracle, bytes) || memcmp(q8_oracle, dst, bytes)) {
        fprintf(stderr, "direct byte mismatch at %u for %zu bytes\n", offset, bytes);
        return -1;
    }
    printf("READ,%u,%zu,%s,%zu,%zu,%zu,%zu\n", offset, bytes, receipt.trace,
           receipt.sd_bytes, receipt.file_bytes, receipt.pi_bytes, receipt.use_bytes);
    ++q8_totals.reads;
    q8_totals.logical += bytes;
    q8_totals.sd_bytes += receipt.sd_bytes;
    q8_totals.file_bytes += receipt.file_bytes;
    q8_totals.pi_bytes += receipt.pi_bytes;
    q8_totals.use_bytes += receipt.use_bytes;
    q8_totals.uses += receipt.uses;
    q8_totals.releases += receipt.releases;
    q8_totals.second += receipt.second;
    return 0;
}

static int q8_session_arm(const char *name, unsigned rams)
{
    printf("ARM,%s\n", name);
    q8_totals = (struct q8_totals){0};
    q8_sd = q8_pi = 0;
    q8_routes = 0;
    q8_digest = 2166136261u;
    q8_session_rams = rams;
    if (q8_open || tb_init(rams ? q8_guest_read : q8_direct_session)) return -1;
    int token = tb_prompt_step(Q8_PROMPT_TOKENS, Q8_PROMPT_COUNT);
    int budget = tb_reply_budget(Q8_PROMPT_COUNT);
    for (int step = 0; step < budget; ++step) {
        if (token < 0) return -1;
        printf("TOKEN,%d,%d\n", step, token);
        if (TB_IS_STOP(token)) {
            if (q8_open || q8_routes != (unsigned)(LAYERS * (Q8_PROMPT_COUNT + step))) return -1;
            printf("END,%u,%" PRIu64 ",%u,%" PRIu64 ",%" PRIu64 ",%u,%" PRIu64
                   ",%u,%" PRIu64 ",%u,%u,%u\n",
                   q8_totals.reads, q8_totals.logical, q8_sd, q8_totals.sd_bytes,
                   q8_totals.file_bytes, q8_pi, q8_totals.pi_bytes,
                   q8_totals.uses, q8_totals.use_bytes, q8_totals.releases,
                   q8_totals.second, (unsigned)q8_open);
            return 0;
        }
        char piece[96];
        int length = tb_piece(token, piece, sizeof piece);
        if (length < 0) return -1;
        printf("PIECE,%d,", step);
        for (int i = 0; i < length; ++i) printf("%02x", (unsigned char)piece[i]);
        putchar('\n');
        if (step+1 < budget) token = tb_step(token);
    }
    fprintf(stderr, "%s exhausted the native reply budget before STOP\n", name);
    return -1;
}

static void q8_session_faults(void)
{
    unsigned char out[16] = {0};
    const struct q8_batch *batch = &q8_batches[1][0];
    struct q8_receipt fault = {.read={.fault=true}};
    assert(q8_bind_read(&fault, 0, out, sizeof out, 2) == JG_DONE);
    struct q8_read *read = &fault.read;
    struct jg_cursor *cursor = &read->cursor;
    assert(jg_run(cursor, batch->actions, batch->length, q8_observe, &fault) == JG_FAULT);
    size_t failed = cursor->next;
    assert(read->held && read->pwd0 && cursor->pi && cursor->used == 0 && read->out == out);
    assert(read->cart[0].state == JG_READY && read->ram[read->held-1].state == JG_BUSY);
    assert(jg_run(cursor, batch->actions, batch->length, q8_observe, &fault) == JG_FAULT);
    assert(cursor->next == failed && read->out == out);

    for (unsigned rams = 1; rams <= 2; ++rams) {
        struct q8_receipt incomplete = {0};
        const struct q8_batch *last = &q8_batches[rams-1][1];
        assert(q8_bind_read(&incomplete, 0, q8_oracle, Q8_HOME + 1, rams) == JG_DONE);
        assert(last->actions[last->length-1].opcode == JG_RELEASE);
        cursor = &incomplete.read.cursor;
        assert(jg_run(cursor, last->actions, last->length-1, q8_observe, &incomplete) == JG_BAD);
        assert(incomplete.read.ram[rams-1].state == JG_USED && cursor->used == 2);
        assert(!cursor->sd && !cursor->pi && !cursor->posted_sd);
        assert(jg_run(cursor, last->actions, last->length, q8_observe, &incomplete) == JG_BAD);
    }
    puts("FAULT,join_sticky,final_release_required");
}

int main(int argc, char **argv)
{
    if (argc != 2 || !(q8_model = fopen(argv[1], "rb"))) return 1;
    if (fseek(q8_model, 0, SEEK_END) || ftell(q8_model) != TB_GGUF_BYTES) return 1;
    if (q8_session_arm("direct", 0) || q8_session_arm("one", 1) || q8_session_arm("two", 2)) {
        fprintf(stderr, "Q8 session failed: %s\n", tb_error());
        return 1;
    }
    q8_session_faults();
    return fclose(q8_model) != 0;
}

/* Author · v6-q8-host · Codex GPT-6 · 01a2c2ee-be82-79f0-8a3d-2d08f7258979 · trial-r79.1 */
