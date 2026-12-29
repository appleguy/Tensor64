#ifndef T64_V8_ASYNC_TRANSPORT_H
#define T64_V8_ASYNC_TRANSPORT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { V8A_SLOTS = 4, V8A_SECTOR = 512 };
enum v8a_role { V8A_GATE, V8A_UP, V8A_DOWN };
enum v8a_result { V8A_ERROR = -1, V8A_READY, V8A_WAIT };
enum v8a_poll { V8A_BUSY, V8A_DONE, V8A_FAILED_IDLE, V8A_UNCERTAIN };
enum v8a_state { V8A_FREE, V8A_ACTIVE, V8A_COMPLETE, V8A_HELD };

struct v8a_route { unsigned layer, expert[4]; };
struct v8a_step { enum v8a_role role; unsigned rank, row_start; };
struct v8a_band {
    uint32_t sector, padded, valid;
    uint16_t payload, cols, rows;
    uint8_t format;
};
struct v8a_ticket { unsigned slot; uint64_t generation; };
struct v8a_slot {
    enum v8a_state state;
    uint64_t generation;
    struct v8a_band band;
};

struct v8a_ops {
    bool (*lookup)(void *, unsigned layer, enum v8a_role, unsigned expert,
                   unsigned row_start, struct v8a_band *);
    /* SD offsets are image-relative sectors. Backend maps the filesystem,
     * splits physical seams, and reports completion only for the full span.
     * A false issue leaves hardware custody uncertain until poll confirms idle.
     * SD command/status callbacks are called only at PI idle. PI callbacks
     * and cache preparation must be safe while SD runs on another cart page. */
    bool (*sd_issue)(void *, uint32_t sector, uint32_t count, uint32_t cart);
    enum v8a_poll (*sd_poll)(void *);
    bool (*pi_issue)(void *, uint32_t cart, void *ram, uint32_t valid);
    enum v8a_poll (*pi_poll)(void *);
    /* Full preparation covers the whole exclusive RAM slot. Selective
     * preparation covers every incoming CPU-read line, including metadata. */
    bool (*prepare)(void *, void *ram, uint32_t capacity,
                    const struct v8a_band *, bool full);
    /* Leave false unless this backend can establish payload PWD0 safely
     * while SD is active. PI issue must always use PWD0 from cart SDRAM. */
    bool pi_during_sd;
};
struct v8a_cart { uint32_t addr, capacity; };
struct v8a_ram { void *addr; uint32_t capacity; bool read_only; };
struct v8a_transport {
    const struct v8a_ops *ops;
    void *context;
    uint32_t image_sectors;
    unsigned carts, rams;
    struct v8a_cart cart[V8A_SLOTS];
    struct v8a_ram ram[V8A_SLOTS];
    struct v8a_slot cs[V8A_SLOTS], rs[V8A_SLOTS];
    bool reused[V8A_SLOTS], fault;
    int sd, pi, pi_cart;
    uint64_t generation;
};

/* Initialize fresh storage while engines are idle and buffers exclusively
 * owned. Single caller, including polling. Buffers stay bound until drained
 * and all acquired RAM tickets are released. */
bool v8a_init(struct v8a_transport *, const struct v8a_ops *, void *,
              uint32_t image_sectors, const struct v8a_cart *, unsigned carts,
              const struct v8a_ram *, unsigned rams);
/* Caller dispatches solver-selected steps only after their live route and
 * dependencies are available. Rank indexes live expert[]; ticket names
 * the resulting bytes. WAIT means no issue and caller may retry. */
enum v8a_result v8a_issue_sd(struct v8a_transport *, const struct v8a_route *,
    struct v8a_step, unsigned cart, struct v8a_ticket *);
/* For route-independent requests, pass an extent from the bound manifest. */
enum v8a_result v8a_issue_extent(struct v8a_transport *, const struct v8a_band *,
    unsigned cart, struct v8a_ticket *);
enum v8a_result v8a_issue_pi(struct v8a_transport *, struct v8a_ticket cart,
    unsigned ram, struct v8a_ticket *);
enum v8a_result v8a_progress(struct v8a_transport *);
enum v8a_result v8a_join(struct v8a_transport *, struct v8a_ticket,
    const void **payload, struct v8a_band *);
bool v8a_release(struct v8a_transport *, struct v8a_ticket);
/* Call on a free RAM slot before reusing it after an external writer or
 * ownership change. Only exclusive read-only slots can use selective prep. */
bool v8a_forget_ram(struct v8a_transport *, unsigned ram);
/* Abandon all unpublished results and poll until both engines prove idle.
 * WAIT retains custody. Acquired RAM remains held until release, including
 * after transport failure. A drained session is terminal. */
enum v8a_result v8a_drain(struct v8a_transport *);
#endif
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · GPT-6.2 Sol · trial-dlq.12.45.24 */
