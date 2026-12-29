#include "packed_trace.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#define NAME(x) #x,
static const char *const phase_names[] = { TPE_PHASES(NAME) };
static const char *const event_names[] = { TPE_EVENTS(NAME) };
static const char *const rail_names[] = { TPE_RAILS(NAME) };
static const char *const cause_names[] = { TPE_CAUSES(NAME) };
#undef NAME

/* Stream fragments so the reader need not allocate an entire header or
 * retain a second trace. Called only after the caller confirms handback. */
bool tpe_export_tsv(const struct tpe_trace *t, bool handback_confirmed,
                    const struct tpe_identity *id, tpe_write_fn write, void *ctx)
{
    if (!handback_confirmed || !t || !t->sealed || !id || !write ||
        (unsigned)t->terminal >= TPE_CAUSE_COUNT) return false;
    const char *const keys[] = { "rom_pin", "manifest_id", "grant_id", "profile_id",
        "prompt_id", "history_id", "input_id", "output_id", "clock_id" };
    const char *const vals[] = { id->rom_pin, id->manifest_id, id->grant_id,
        id->profile_id, id->prompt_id, id->history_id, id->input_id, id->output_id,
        id->clock_id };
    const unsigned fields = sizeof keys / sizeof keys[0];
    for (unsigned i = 0; i <= fields; ++i) {
        const char *v = i == fields ? id->plan_id : vals[i];
        if (!v || !*v || strpbrk(v, "\t\r\n") || strlen(v) > UINT32_MAX)
            return false;
    }
    for (uint32_t i = 0; i < t->emitted; ++i) {
        const struct tpe_row *r = t->rows + i;
        if (r->key.phase >= TPE_PHASE_COUNT || r->event >= TPE_EVENT_COUNT ||
            r->rail >= TPE_RAIL_COUNT || r->cause >= TPE_CAUSE_COUNT) return false;
    }
    char buf[256];
#define SEND(s) do { const char *str_ = (s); \
    if (write(ctx, str_, (unsigned)strlen(str_))) return false; } while (0)
#define PRINT(...) do { int n_ = snprintf(buf, sizeof buf, __VA_ARGS__); \
    if (n_ < 0 || (unsigned)n_ >= sizeof buf || write(ctx, buf, (unsigned)n_)) \
        return false; } while (0)
    PRINT("schema=tick-packed-events-v1\tsource=observed\tdecision=%" PRIu32
          "\torigin_count=%" PRIu64 "\thz=%" PRIu32 "\tplan_id=",
          t->decision, t->origin_count, t->hz);
    SEND(id->plan_id);
    PRINT("\tcapacity=%" PRIu32 "\temitted=%" PRIu32 "\tlost=%" PRIu64
          "\tcomplete=%d\tcoverage=", t->capacity, t->emitted, t->lost,
          (int)tpe_complete(t));
    /* Post-capture histogram. One rail at a time to bound stack usage. */
    bool any = false;
    for (unsigned rail = 0; rail < TPE_RAIL_COUNT; ++rail) {
        uint32_t signals[TPE_EVENT_COUNT] = {0};
        for (uint32_t i = 0; i < t->emitted; ++i)
            if (t->rows[i].rail == rail) ++signals[t->rows[i].event];
        for (unsigned e = 0; e < TPE_EVENT_COUNT; ++e) {
            if (!signals[e]) continue;
            PRINT("%s%s.%s:%" PRIu32, any ? "," : "", rail_names[rail],
                  event_names[e], signals[e]);
            any = true;
        }
    }
    if (!any) SEND("none");
    for (unsigned i = 0; i < fields; ++i) {
        PRINT("\t%s=", keys[i]);
        SEND(vals[i]);
    }
    PRINT("\tterminal=%s\tclock_error=%d\n", cause_names[t->terminal],
          (int)t->clock_error);
    SEND("seq\tcount\tphase\tlayer\top_id\trequest_id\tpacket_id\tlease_id"
         "\tconsumer_id\tevent\trail\tcause\tdetail\n");
    for (uint32_t i = 0; i < t->emitted; ++i) {
        const struct tpe_row *r = t->rows + i;
        const struct tpe_key *k = &r->key;
        PRINT("%" PRIu32 "\t%" PRIu64 "\t%s\t%u\t%" PRIu32 "\t%" PRIu32
              "\t%" PRIu32 "\t%" PRIu32 "\t%" PRIu32 "\t%s\t%s\t%s\t%" PRIu32 "\n",
              i, r->count, phase_names[k->phase], (unsigned)k->layer,
              k->op_id, k->request_id, k->packet_id, k->lease_id, k->consumer_id,
              event_names[r->event], rail_names[r->rail], cause_names[r->cause],
              r->detail);
    }
#undef PRINT
#undef SEND
    return true;
}
/* packed-emitter · Codex GPT-6 · 01a2bfff-2bdd-7d91-a448-e3a175253fd0 · trial-r79 */
